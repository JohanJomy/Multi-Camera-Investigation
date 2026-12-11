import queue
import threading
from datetime import timedelta
from uuid import UUID

import cv2
from fastapi import APIRouter, Depends, HTTPException
from psycopg.types.json import Jsonb

import auth
import db
import detector
import settings_svc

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
            # Clear previous detections/tracklets on re-ingest (Section 5.3)
            cur.execute("DELETE FROM detection WHERE video_id = %s", (video_id,))
            cur.execute("DELETE FROM tracklet WHERE video_id = %s", (video_id,))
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
        _update_job(
            job_id,
            "detect_track",
            0.0,
            f"Running RT-DETR on {det_model.device} (@ {sample_fps} fps, step={step})...",
        )
        det_rows: list[tuple] = []
        frame_idx = 0
        sampled_count = 0

        while True:
            if cancel_ev.is_set():
                raise _CancelledError()

            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                sampled_count += 1
                ts = video["start_time"] + timedelta(seconds=frame_idx / fps)
                dets = det_model.detect(frame_bgr)
                for d in dets:
                    if d.cls in det_classes and d.conf >= det_conf:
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
                                None,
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

            frame_idx += 1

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
                    "UPDATE video SET status = 'done', sample_fps_used = %s WHERE id = %s",
                    (sample_fps, video_id),
                )
            conn.commit()

        _update_job(
            job_id,
            "done",
            1.0,
            f"Done ({det_model.device}): {len(det_rows)} detections across {sampled_count} sampled frames (@ {sample_fps} fps).",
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

