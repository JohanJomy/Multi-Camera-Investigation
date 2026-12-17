from collections import Counter
import queue
import threading
from datetime import timedelta
from uuid import UUID

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from psycopg.types.json import Jsonb

import auth
import attributes
import config
import crops
import db
import detector
import embedder
import settings_svc
import tracker
import vlm

router = APIRouter(prefix="/api", tags=["ingest"])

_job_queue: queue.Queue[tuple[UUID, UUID]] = queue.Queue()
_worker_started = False
_worker_lock = threading.Lock()
_cancel_events: dict[UUID, threading.Event] = {}
_cancel_lock = threading.Lock()


class _CancelledError(Exception):
    pass


def _get_cancel_event(video_id: UUID, reset: bool = False) -> threading.Event:
    with _cancel_lock:
        ev = _cancel_events.get(video_id)
        if ev is None or reset:
            ev = threading.Event()
            _cancel_events[video_id] = ev
        return ev


def mark_stale_jobs_failed() -> None:
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingest_job
                SET stage = 'failed', message = 'Interrupted by server restart', finished_at = now()
                WHERE stage IN ('queued', 'detect_track', 'select_crops', 'vlm_tag', 'embed')
                """
            )
            cur.execute(
                """
                UPDATE video
                SET status = 'failed'
                WHERE status IN ('queued', 'running')
                """
            )
        conn.commit()


def _ensure_worker() -> None:
    global _worker_started
    with _worker_lock:
        if not _worker_started:
            t = threading.Thread(target=_worker_loop, daemon=True, name="ingest-worker")
            t.start()
            _worker_started = True


def _worker_loop() -> None:
    while True:
        job_id, video_id = _job_queue.get()
        try:
            _run_job(job_id, video_id)
        except Exception as exc:  # pragma: no cover
            print(f"[ingest] unexpected worker error for job {job_id}: {exc}")
        finally:
            _job_queue.task_done()


def _update_job(job_id: UUID, stage: str, progress: float, message: str | None = None, finished: bool = False) -> None:
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            if finished:
                cur.execute(
                    """
                    UPDATE ingest_job
                    SET stage = %s, progress = %s, message = %s, finished_at = now()
                    WHERE id = %s
                    """,
                    (stage, progress, message, job_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE ingest_job
                    SET stage = %s, progress = %s, message = %s
                    WHERE id = %s
                    """,
                    (stage, progress, message, job_id),
                )
        conn.commit()


def _run_job(job_id: UUID, video_id: UUID) -> None:
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM video WHERE id = %s", (video_id,))
            video = cur.fetchone()
            cur.execute("SELECT settings_snapshot FROM ingest_job WHERE id = %s", (job_id,))
            job_row = cur.fetchone()
            if not video or not job_row:
                return

            settings = job_row["settings_snapshot"]
            # Clear previous detections/tracklets/crops on re-ingest (Section 5.3)
            cur.execute("DELETE FROM detection WHERE video_id = %s", (video_id,))
            cur.execute("DELETE FROM tracklet WHERE video_id = %s", (video_id,))
            crops.clear_video_crops(video_id)
            cur.execute("UPDATE video SET status = 'running' WHERE id = %s", (video_id,))
            cur.execute(
                """
                UPDATE ingest_job
                SET stage = 'detect_track', progress = 0, started_at = now(), message = 'Loading RT-DETR...'
                WHERE id = %s
                """,
                (job_id,),
            )
        conn.commit()

    cancel_ev = _get_cancel_event(video_id)
    if cancel_ev.is_set():
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE video SET status = 'registered' WHERE id = %s", (video_id,))
            conn.commit()
        _update_job(job_id, "failed", 0.0, "Stopped by user", finished=True)
        return

    cap = cv2.VideoCapture(video["file_path"])
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video['file_path']}")

        fps = float(video["fps"] or cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(video["n_frames"] or cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_fps = float(settings.get("sample_fps", 5.0))
        det_conf = float(settings.get("det_conf", 0.40))
        det_classes = set(settings.get("det_classes", ["person", "bicycle", "car", "motorcycle", "bus", "truck"]))
        step = max(1, round(fps / sample_fps))

        det_model = detector.get_detector()
        det_model._load()
        byte_tracker = tracker.ByteTrackTracker(
            track_high_thresh=float(settings.get("track_high_thresh", 0.35)),
            track_low_thresh=float(settings.get("track_low_thresh", 0.1)),
            new_track_thresh=float(settings.get("new_track_thresh", 0.4)),
            track_buffer=int(settings.get("track_buffer_frames", 10)),
            match_thresh=float(settings.get("match_thresh", 0.9)),
        )
        min_tracklet_len = int(settings.get("min_tracklet_len", 2))

        _update_job(
            job_id,
            "detect_track",
            0.0,
            f"Running RT-DETR + ByteTrack on {det_model.device} (@ {sample_fps} fps, step={step})...",
        )
        det_rows: list[tuple] = []
        frame_idx = 0
        sampled_count = 0

        while True:
            if cancel_ev.is_set():
                raise _CancelledError()

            if frame_idx % step == 0:
                if not cap.grab():
                    break
                ok, frame_bgr = cap.retrieve()
                if not ok or frame_bgr is None:
                    break

                sampled_count += 1
                ts = video["start_time"] + timedelta(seconds=frame_idx / fps)
                dets = det_model.detect(frame_bgr)
                filtered = [d for d in dets if d.cls in det_classes and d.conf >= det_conf]
                tracked = byte_tracker.update(filtered, frame_idx)
                tracked_map = {
                    (t.x1, t.y1, t.x2, t.y2, t.cls, t.conf): t.track_key
                    for t in tracked
                }
                for d in filtered:
                    tkey = tracked_map.get((d.x1, d.y1, d.x2, d.y2, d.cls, d.conf))
                    det_rows.append(
                        (
                            video_id,
                            None,
                            frame_idx,
                            ts,
                            d.x1,
                            d.y1,
                            d.x2,
                            d.y2,
                            d.cls,
                            d.conf,
                            tkey,
                        )
                    )

                if sampled_count % 2 == 0 and total_frames > 0:
                    prog = min(0.95, frame_idx / total_frames)
                    _update_job(
                        job_id,
                        "detect_track",
                        prog,
                        f"[{det_model.device}] Frame {frame_idx}/{total_frames} (sampled {sampled_count}) — {len(det_rows)} detections",
                    )
            else:
                if not cap.grab():
                    break

            frame_idx += 1

        n_tracklets = 0
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                if det_rows:
                    cur.executemany(
                        """
                        INSERT INTO detection (
                            video_id, tracklet_id, frame_idx, ts,
                            x1, y1, x2, y2, det_class, det_conf, track_key
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        det_rows,
                    )
                    cur.execute(
                        """
                        SELECT id, track_key, frame_idx, ts, det_class
                        FROM detection
                        WHERE video_id = %s AND track_key IS NOT NULL
                        ORDER BY frame_idx ASC
                        """,
                        (video_id,),
                    )
                    by_key: dict[int, list[dict]] = {}
                    for r in cur.fetchall():
                        by_key.setdefault(r["track_key"], []).append(r)

                    for tkey, trows in by_key.items():
                        if len(trows) < min_tracklet_len:
                            continue
                        n_tracklets += 1
                        det_class = Counter(r["det_class"] for r in trows).most_common(1)[0][0]
                        subject_type = "person" if det_class == "person" else "vehicle"
                        cur.execute(
                            """
                            INSERT INTO tracklet (
                                case_id, camera_id, video_id, track_key,
                                subject_type, det_class, first_frame, last_frame,
                                first_seen, last_seen, n_detections, status
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                            RETURNING id
                            """,
                            (
                                video["case_id"],
                                video["camera_id"],
                                video_id,
                                tkey,
                                subject_type,
                                det_class,
                                trows[0]["frame_idx"],
                                trows[-1]["frame_idx"],
                                trows[0]["ts"],
                                trows[-1]["ts"],
                                len(trows),
                            ),
                        )
                        tracklet_id = cur.fetchone()["id"]
                        det_ids = [r["id"] for r in trows]
                        cur.execute(
                            "UPDATE detection SET tracklet_id = %s WHERE id = ANY(%s)",
                            (tracklet_id, det_ids),
                        )
            conn.commit()

        # Stage 2: select_crops ------------------------------------------------
        n_crops = 0
        if n_tracklets > 0:
            _update_job(
                job_id,
                "select_crops",
                0.0,
                f"Scoring and selecting best crops for {n_tracklets} tracklets...",
            )
            crops_per_tracklet = int(settings.get("crops_per_tracklet", 3))
            crop_min_conf = float(settings.get("crop_min_conf", 0.5))
            edge_margin = float(settings.get("edge_margin_px", 4))
            crop_padding = float(settings.get("crop_padding", 0.08))
            p_raw = settings.get("min_crop_px_person", [48, 96])
            v_raw = settings.get("min_crop_px_vehicle", [64, 64])
            min_person = (float(p_raw[0]), float(p_raw[1]))
            min_vehicle = (float(v_raw[0]), float(v_raw[1]))
            frame_w = int(video["width"] or cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            frame_h = int(video["height"] or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            with db.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, subject_type FROM tracklet WHERE video_id = %s",
                        (video_id,),
                    )
                    tracklets_list = cur.fetchall()
                    cur.execute(
                        """
                        SELECT id, tracklet_id, frame_idx, x1, y1, x2, y2, det_conf
                        FROM detection
                        WHERE video_id = %s AND tracklet_id IS NOT NULL
                        ORDER BY frame_idx ASC
                        """,
                        (video_id,),
                    )
                    dets_by_tracklet: dict[UUID, list[dict]] = {}
                    for drow in cur.fetchall():
                        dets_by_tracklet.setdefault(drow["tracklet_id"], []).append(drow)

            # Quality gate per tracklet
            candidates_by_tracklet: dict[UUID, list[dict]] = {}
            needed_frames: set[int] = set()
            failed_tracklets: list[UUID] = []

            for tr in tracklets_list:
                tid = tr["id"]
                stype = tr["subject_type"]
                min_w, min_h = min_person if stype == "person" else min_vehicle
                tdets = dets_by_tracklet.get(tid, [])
                passing = [
                    d
                    for d in tdets
                    if crops._passes_gate(d, frame_w, frame_h, min_w, min_h, edge_margin, crop_min_conf, relax=False)
                ]
                if not passing:
                    passing = [
                        d
                        for d in tdets
                        if crops._passes_gate(d, frame_w, frame_h, min_w, min_h, edge_margin, crop_min_conf, relax=True)
                    ]
                if not passing:
                    failed_tracklets.append(tid)
                    continue
                candidates_by_tracklet[tid] = passing
                for d in passing:
                    needed_frames.add(int(d["frame_idx"]))

            # Score passing detections in one sequential forward pass and keep top-k crop patches in memory
            dets_by_frame: dict[int, list[tuple[UUID, str, dict]]] = {}
            stype_map = {tr["id"]: tr["subject_type"] for tr in tracklets_list}
            for tid, tdets in candidates_by_tracklet.items():
                for d in tdets:
                    dets_by_frame.setdefault(int(d["frame_idx"]), []).append((tid, stype_map[tid], d))

            scored_by_tracklet: dict[UUID, list[dict]] = {}
            if needed_frames:
                max_needed = max(needed_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cur_idx = 0
                scored_frames = 0
                total_needed = len(needed_frames)
                while cur_idx <= max_needed:
                    if cancel_ev.is_set():
                        raise _CancelledError()
                    if cur_idx in needed_frames:
                        if not cap.grab():
                            break
                        ok_f, frame_bgr = cap.retrieve()
                        if not ok_f or frame_bgr is None:
                            break
                        scored_frames += 1
                        for tid, stype, d in dets_by_frame.get(cur_idx, []):
                            q, sharp, area_px = crops.score_detection_crop(frame_bgr, d, stype)
                            crop_patch = crops.extract_padded_crop(frame_bgr, d, crop_padding)
                            scored_by_tracklet.setdefault(tid, []).append(
                                {
                                    "det": d,
                                    "quality": q,
                                    "sharpness": sharp,
                                    "area_px": area_px,
                                    "patch": crop_patch,
                                }
                            )
                        if scored_frames % 10 == 0 and total_needed:
                            _update_job(
                                job_id,
                                "select_crops",
                                min(0.85, scored_frames / float(total_needed)),
                                f"Scored {scored_frames}/{total_needed} candidate frames...",
                            )
                    else:
                        if not cap.grab():
                            break
                    cur_idx += 1

            # Pick top-k per tracklet and write compressed JPEGs without a second video pass
            crop_db_rows: list[tuple] = []
            tracklet_quality_updates: list[tuple] = []

            for tid, slist in scored_by_tracklet.items():
                slist.sort(key=lambda item: item["quality"], reverse=True)
                top_k = slist[:crops_per_tracklet]
                if not top_k:
                    failed_tracklets.append(tid)
                    continue
                tracklet_quality_updates.append((top_k[0]["quality"], tid))
                for rank, item in enumerate(top_k, start=1):
                    d = item["det"]
                    rel_path = f"crops/{video_id}/{tid}_{rank}.jpg"
                    out_path = config.DATA_DIR / rel_path
                    crops.save_crop_image(item["patch"], out_path)
                    crop_db_rows.append(
                        (
                            tid,
                            d["id"],
                            rank,
                            rel_path,
                            item["sharpness"],
                            item["area_px"],
                            item["quality"],
                        )
                    )
                    n_crops += 1
                slist.clear()

            with db.get_conn() as conn:
                with conn.cursor() as cur:
                    if crop_db_rows:
                        cur.executemany(
                            """
                            INSERT INTO tracklet_crop (
                                tracklet_id, detection_id, rank, crop_path,
                                sharpness, area_px, quality
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            crop_db_rows,
                        )
                    if tracklet_quality_updates:
                        cur.executemany(
                            "UPDATE tracklet SET quality = %s WHERE id = %s",
                            tracklet_quality_updates,
                        )
                    if failed_tracklets:
                        cur.execute(
                            "UPDATE tracklet SET status = 'failed' WHERE id = ANY(%s)",
                            (failed_tracklets,),
                        )
                conn.commit()

        # Stage 3: vlm_tag -----------------------------------------------------
        n_tagged = 0
        n_vlm_failed = 0
        if n_crops > 0:
            enable_soft_biometrics = bool(settings.get("enable_soft_biometrics", False))
            vlm_client = vlm.get_vlm_client()
            _update_job(
                job_id,
                "vlm_tag",
                0.0,
                f"Extracting attributes with {vlm_client.model_version}...",
            )

            with db.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, subject_type, det_class
                        FROM tracklet
                        WHERE video_id = %s AND status = 'pending'
                        ORDER BY first_frame ASC
                        """,
                        (video_id,),
                    )
                    pending_tracklets = cur.fetchall()
                    cur.execute(
                        """
                        SELECT tc.tracklet_id, tc.rank, tc.crop_path
                        FROM tracklet_crop tc
                        JOIN tracklet t ON t.id = tc.tracklet_id
                        WHERE t.video_id = %s
                        ORDER BY tc.tracklet_id, tc.rank ASC
                        """,
                        (video_id,),
                    )
                    crops_by_tracklet: dict[UUID, list[dict]] = {}
                    for crow in cur.fetchall():
                        crops_by_tracklet.setdefault(crow["tracklet_id"], []).append(crow)

            total_tr = len(pending_tracklets)
            for idx_t, tr in enumerate(pending_tracklets, start=1):
                if cancel_ev.is_set():
                    raise _CancelledError()

                tid = tr["id"]
                tc_list = crops_by_tracklet.get(tid, [])
                crop_outputs: list[dict] = []
                for tc in tc_list:
                    cpath = config.DATA_DIR / tc["crop_path"]
                    if not cpath.is_file():
                        continue
                    try:
                        img_bytes = cpath.read_bytes()
                        parsed = vlm_client.extract(
                            img_bytes,
                            tr["subject_type"],
                            tr["det_class"],
                            enable_soft_biometrics=enable_soft_biometrics,
                        )
                        crop_outputs.append(parsed)
                    except Exception as exc:
                        print(f"[vlm_tag] crop {tc['crop_path']} failed: {exc}")

                with db.get_conn() as conn:
                    with conn.cursor() as cur:
                        if not crop_outputs:
                            n_vlm_failed += 1
                            cur.execute(
                                "UPDATE tracklet SET status = 'failed' WHERE id = %s",
                                (tid,),
                            )
                        else:
                            attr_rows, caption = attributes.vote_attributes(
                                crop_outputs,
                                tr["subject_type"],
                                enable_soft_biometrics=enable_soft_biometrics,
                            )
                            if attr_rows:
                                cur.executemany(
                                    """
                                    INSERT INTO attribute (tracklet_id, key, value, confidence, model_version)
                                    VALUES (%s, %s, %s, %s, %s)
                                    """,
                                    [
                                        (tid, k, v, conf, vlm_client.model_version)
                                        for k, v, conf in attr_rows
                                    ],
                                )
                            cur.execute(
                                """
                                UPDATE tracklet
                                SET caption = %s, vlm_model = %s, status = 'tagged'
                                WHERE id = %s
                                """,
                                (caption, vlm_client.model_version, tid),
                            )
                            n_tagged += 1
                    conn.commit()

                if total_tr > 0:
                    _update_job(
                        job_id,
                        "vlm_tag",
                        idx_t / float(total_tr),
                        f"VLM tagged {idx_t}/{total_tr} tracklets ({n_tagged} tagged, {n_vlm_failed} failed)...",
                    )

        # Stage 4: embed -------------------------------------------------------
        n_embedded = 0
        if n_tagged > 0:
            if hasattr(det_model, "release_cache"):
                det_model.release_cache()
            embed_model = embedder.get_embedder()
            _update_job(
                job_id,
                "embed",
                0.0,
                f"Loading {embed_model.model_version}...",
            )
            with db.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id FROM tracklet
                        WHERE video_id = %s AND status = 'tagged'
                        ORDER BY first_frame ASC
                        """,
                        (video_id,),
                    )
                    tagged_tracklets = cur.fetchall()
                    cur.execute(
                        """
                        SELECT tc.tracklet_id, tc.crop_path
                        FROM tracklet_crop tc
                        JOIN tracklet t ON t.id = tc.tracklet_id
                        WHERE t.video_id = %s AND t.status = 'tagged'
                        ORDER BY tc.tracklet_id, tc.rank ASC
                        """,
                        (video_id,),
                    )
                    embed_crops: dict[UUID, list] = {}
                    for crow in cur.fetchall():
                        cpath = config.DATA_DIR / crow["crop_path"]
                        if cpath.is_file():
                            embed_crops.setdefault(crow["tracklet_id"], []).append(cpath)

            total_emb = len(tagged_tracklets)
            for idx_e, tr in enumerate(tagged_tracklets, start=1):
                if cancel_ev.is_set():
                    raise _CancelledError()
                tid = tr["id"]
                paths = embed_crops.get(tid, [])
                if not paths:
                    continue
                vecs = embed_model.image(paths)
                if len(vecs) == 0:
                    continue
                mean_vec = vecs.mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 0:
                    mean_vec = mean_vec / norm
                vec_literal = "[" + ",".join(f"{float(x):.7f}" for x in mean_vec) + "]"

                with db.get_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO embedding (tracklet_id, model_version, vec)
                            VALUES (%s, %s, %s::vector)
                            ON CONFLICT (tracklet_id, model_version)
                            DO UPDATE SET vec = EXCLUDED.vec
                            """,
                            (tid, embed_model.model_version, vec_literal),
                        )
                    conn.commit()
                n_embedded += 1
                if idx_e % 5 == 0 or idx_e == total_emb:
                    _update_job(
                        job_id,
                        "embed",
                        idx_e / float(total_emb),
                        f"Embedded {idx_e}/{total_emb} tracklets ({embed_model.model_version})...",
                    )

        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE video SET status = 'done', sample_fps_used = %s WHERE id = %s",
                    (sample_fps, video_id),
                )
            conn.commit()

        _update_job(
            job_id,
            "done",
            1.0,
            f"Done ({det_model.device}): {len(det_rows)} detections, {n_tracklets} tracklets, {n_crops} crops, {n_tagged} VLM-tagged, {n_embedded} embedded (@ {sample_fps} fps).",
            finished=True,
        )
    except _CancelledError:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE video SET status = 'registered' WHERE id = %s", (video_id,))
            conn.commit()
        _update_job(job_id, "failed", 0.0, "Stopped by user", finished=True)
    except Exception as exc:
        with db.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE video SET status = 'failed' WHERE id = %s", (video_id,))
            conn.commit()
        _update_job(job_id, "failed", 0.0, str(exc), finished=True)
    finally:
        cap.release()


@router.post("/videos/{video_id}/ingest")
def start_ingest(video_id: UUID, user: str = Depends(auth.require_user)):
    _ensure_worker()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, case_id FROM video WHERE id = %s", (video_id,))
            video = cur.fetchone()
            if not video:
                raise HTTPException(status_code=404, detail="Video not found")

            snapshot = settings_svc.resolve_settings(video["case_id"])
            cur.execute("UPDATE video SET status = 'queued' WHERE id = %s", (video_id,))
            cur.execute(
                """
                INSERT INTO ingest_job (video_id, stage, progress, message, settings_snapshot)
                VALUES (%s, 'queued', 0, 'Queued for RT-DETR detection', %s)
                RETURNING id
                """,
                (video_id, Jsonb(snapshot)),
            )
            job = cur.fetchone()
            db.write_audit(cur, user, "ingest_start", "video", video_id, {"job_id": str(job["id"])})
        conn.commit()

    _get_cancel_event(video_id, reset=True)
    _job_queue.put((job["id"], video_id))
    return {"job_id": job["id"]}


@router.post("/videos/{video_id}/cancel")
def cancel_ingest(video_id: UUID, user: str = Depends(auth.require_user)):
    ev = _get_cancel_event(video_id)
    ev.set()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM video WHERE id = %s", (video_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Video not found")
            if row["status"] == "queued":
                cur.execute("UPDATE video SET status = 'registered' WHERE id = %s", (video_id,))
                cur.execute(
                    """
                    UPDATE ingest_job
                    SET stage = 'failed', message = 'Stopped by user', finished_at = now()
                    WHERE video_id = %s AND stage = 'queued'
                    """,
                    (video_id,),
                )
            db.write_audit(cur, user, "ingest_cancel", "video", video_id)
        conn.commit()
    return {"ok": True}


@router.get("/jobs/{job_id}")
def get_job(job_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM ingest_job WHERE id = %s", (job_id,))
            job = cur.fetchone()
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            return job

