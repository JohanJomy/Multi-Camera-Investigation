import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from psycopg.types.json import Jsonb
from pydantic import BaseModel

import auth
import config
import db
import detector
import embedder
import llm
import settings_svc
import vlm
import vocab

router = APIRouter(prefix="/api", tags=["queries"])

QUERY_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
COLOUR_KEYS = {"upper_clothing_colour", "lower_clothing_colour", "colour"}


class SearchCreate(BaseModel):
    text: str | None = None
    image_id: str | None = None
    box_idx: int | None = None
    subject_type: str | None = None
    anchor_camera_id: UUID | None = None
    anchor_lat: float | None = None
    anchor_lon: float | None = None
    anchor_time: datetime | None = None
    anchor_direction: str = "both"


def _queries_dir() -> Path:
    d = config.DATA_DIR / "queries"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _subject_type_for_class(det_class: str) -> str:
    return "person" if det_class == "person" else "vehicle"


@router.post("/queries/detect")
async def detect_query_image(
    file: UploadFile = File(...),
    user: str = Depends(auth.require_user),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image")

    h, w = img_bgr.shape[:2]
    image_id = str(uuid4())
    qdir = _queries_dir()
    img_path = qdir / f"{image_id}.jpg"
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode query image")
    img_path.write_bytes(buf.tobytes())

    det = detector.get_detector()
    raw_dets = det.detect(img_bgr)
    boxes = []
    for d in raw_dets:
        if d.cls not in QUERY_CLASSES or d.conf < 0.25:
            continue
        boxes.append(
            {
                "idx": len(boxes),
                "x1": round(float(d.x1), 1),
                "y1": round(float(d.y1), 1),
                "x2": round(float(d.x2), 1),
                "y2": round(float(d.y2), 1),
                "cls": d.cls,
                "conf": round(float(d.conf), 4),
                "subject_type": _subject_type_for_class(d.cls),
            }
        )

    (qdir / f"{image_id}.json").write_text(
        json.dumps({"width": w, "height": h, "boxes": boxes}),
        encoding="utf-8",
    )

    return {
        "image_id": image_id,
        "image_url": f"/media/queries/{image_id}.jpg",
        "width": w,
        "height": h,
        "boxes": boxes,
    }


def _score_attribute_field(key: str, q_val: Any, cand_val: str | None, cand_conf: float) -> tuple[float, str]:
    if not cand_val or cand_val == "unknown":
        return 0.3 * (0.5 + 0.5 * cand_conf), "unknown"
    if key == "accessories" and isinstance(q_val, list):
        cand_items = set(cand_val.split(",")) if cand_val else set()
        q_items = set(q_val)
        if not q_items:
            return 0.0, "mismatch"
        overlap = len(q_items & cand_items) / float(len(q_items | cand_items))
        status = "exact" if overlap == 1.0 else ("partial" if overlap > 0 else "mismatch")
        return overlap * (0.5 + 0.5 * cand_conf), status
    q_str = str(q_val).lower() if isinstance(q_val, bool) else str(q_val)
    if cand_val == q_str:
        return 1.0 * (0.5 + 0.5 * cand_conf), "exact"
    if key in COLOUR_KEYS and cand_val in vocab.COLOUR_NEIGHBOURS.get(q_str, set()):
        return 0.5 * (0.5 + 0.5 * cand_conf), "family"
    return 0.0, "mismatch"


@router.post("/cases/{case_id}/searches")
def create_search(
    case_id: UUID,
    body: SearchCreate,
    user: str = Depends(auth.require_user),
):
    text = (body.text or "").strip() or None
    image_id = (body.image_id or "").strip() or None
    if not text and not image_id:
        raise HTTPException(status_code=400, detail="Provide a text description, an image, or both")

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM cases WHERE id = %s", (case_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Case not found")

    cfg = settings_svc.resolve_settings(case_id)
    enable_soft = bool(cfg.get("enable_soft_biometrics", False))

    parsed_text: dict[str, Any] = {"attributes": {}}
    q_txt_vec: np.ndarray | None = None
    emb = embedder.get_embedder()

    if text:
        parsed_text = llm.get_llm_client().parse_query(text)
        q_txt_vec = emb.text(text)

    img_attrs: dict[str, Any] = {}
    q_img_vec: np.ndarray | None = None
    query_image_rel: str | None = None
    query_bbox: list[float] | None = None
    box_subject_type: str | None = None

    if image_id:
        qdir = _queries_dir()
        img_path = (qdir / f"{image_id}.jpg").resolve()
        if not img_path.is_relative_to(qdir.resolve()) or not img_path.is_file():
            raise HTTPException(status_code=404, detail="Query image not found")

        query_image_rel = f"queries/{image_id}.jpg"
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Failed to read query image")
        h, w = img_bgr.shape[:2]

        det_class = "person"
        meta_path = qdir / f"{image_id}.json"
        if body.box_idx is not None and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            boxes = meta.get("boxes", [])
            chosen = next((b for b in boxes if b.get("idx") == body.box_idx), None)
            if chosen is None:
                raise HTTPException(status_code=400, detail="Invalid box_idx")
            x1 = max(0, int(chosen["x1"]))
            y1 = max(0, int(chosen["y1"]))
            x2 = min(w, int(chosen["x2"]))
            y2 = min(h, int(chosen["y2"]))
            query_bbox = [float(x1), float(y1), float(x2), float(y2)]
            det_class = chosen.get("cls", "person")
            box_subject_type = chosen.get("subject_type")
            crop_bgr = img_bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                crop_bgr = img_bgr
        else:
            crop_bgr = img_bgr

        ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode query crop")
        crop_jpeg = buf.tobytes()

        eff_stype_for_vlm = body.subject_type or box_subject_type or parsed_text.get("subject_type") or "person"
        if eff_stype_for_vlm not in ("person", "vehicle"):
            eff_stype_for_vlm = "person"
        det_hint = det_class if eff_stype_for_vlm == "person" or det_class != "person" else "car"

        vlm_raw = vlm.get_vlm_client().extract(
            crop_jpeg,
            subject_type=eff_stype_for_vlm,
            det_class=det_hint,
            enable_soft_biometrics=enable_soft,
        )
        for k, val in vlm_raw.items():
            if k in ("caption", "distinguishing_marks"):
                continue
            if val == "unknown" or val == [] or val is None:
                continue
            img_attrs[k] = val

        q_img_vec = emb.image([crop_jpeg])[0]

    subject_type = body.subject_type or box_subject_type or parsed_text.get("subject_type")
    if subject_type not in ("person", "vehicle"):
        subject_type = None

    # Merge attributes: image-derived first (weight 0.7), overridden by text (weight 1.0)
    merged_attrs: dict[str, dict[str, Any]] = {}
    for k, val in img_attrs.items():
        merged_attrs[k] = {"value": val, "source": "image"}
    for k, val in parsed_text.get("attributes", {}).items():
        merged_attrs[k] = {"value": val, "source": "text"}

    text_image_mix = float(cfg.get("text_image_mix", 0.3))
    if q_img_vec is not None and q_txt_vec is not None:
        primary_vec = (1.0 - text_image_mix) * q_img_vec + text_image_mix * q_txt_vec
        norm = float(np.linalg.norm(primary_vec))
        if norm > 0:
            primary_vec = primary_vec / norm
        weights = {
            "embedding": float(cfg.get("w_image_embedding", 0.5)),
            "attribute": float(cfg.get("w_image_attribute", 0.3)),
            "quality": float(cfg.get("w_image_quality", 0.1)),
        }
    elif q_img_vec is not None:
        primary_vec = q_img_vec
        weights = {
            "embedding": float(cfg.get("w_image_embedding", 0.5)),
            "attribute": float(cfg.get("w_image_attribute", 0.3)),
            "quality": float(cfg.get("w_image_quality", 0.1)),
        }
    else:
        assert q_txt_vec is not None
        primary_vec = q_txt_vec
        weights = {
            "embedding": float(cfg.get("w_text_embedding", 0.3)),
            "attribute": float(cfg.get("w_text_attribute", 0.5)),
            "quality": float(cfg.get("w_text_quality", 0.1)),
        }

    qvec_str = "[" + ",".join(f"{x:.8f}" for x in primary_vec.astype(np.float32).tolist()) + "]"
    top_k = int(cfg.get("vector_top_k", 300))
    final_top_n = int(cfg.get("final_top_n", 50))
    prefilter_req = str(cfg.get("prefilter_mode", "relaxed")).lower()
    if prefilter_req not in ("strict", "relaxed", "off"):
        prefilter_req = "relaxed"
    attr_conf_min = float(cfg.get("attr_conf_min", 0.5))
    min_candidates = int(cfg.get("min_candidates", 20))
    dedupe_window_s = float(cfg.get("dedupe_window_s", 5))
    dedupe_sim = float(cfg.get("dedupe_sim", 0.92))

    # Determine main colour pre-filter key and value (if named in query)
    colour_key = "colour" if subject_type == "vehicle" else "upper_clothing_colour"
    q_colour_val = merged_attrs.get(colour_key, {}).get("value")
    if q_colour_val in (None, "unknown", "multicolour"):
        q_colour_val = None

    mode_chain = {"strict": ["strict", "relaxed", "off"], "relaxed": ["relaxed", "off"], "off": ["off"]}[prefilter_req]
    if not q_colour_val:
        mode_chain = ["off"]

    prefilter_used = "off"
    candidates: list[dict[str, Any]] = []

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            for mode in mode_chain:
                if mode == "strict" and q_colour_val:
                    allowed_colours = [q_colour_val]
                    colour_filter_off = False
                elif mode == "relaxed" and q_colour_val:
                    allowed_colours = sorted(vocab.COLOUR_NEIGHBOURS.get(q_colour_val, {q_colour_val}))
                    colour_filter_off = False
                else:
                    allowed_colours = []
                    colour_filter_off = True

                cur.execute(
                    """
                    WITH cand AS (
                        SELECT t.id
                        FROM tracklet t
                        WHERE t.case_id = %s
                          AND t.status = 'tagged'
                          AND (%s::text IS NULL OR t.subject_type = %s::text)
                          AND (
                              %s::boolean
                              OR EXISTS (
                                  SELECT 1 FROM attribute a
                                  WHERE a.tracklet_id = t.id
                                    AND a.key = %s
                                    AND a.value = ANY(%s::text[])
                                    AND a.confidence >= %s
                              )
                          )
                    )
                    SELECT t.id AS tracklet_id, t.subject_type, t.det_class, t.first_seen, t.last_seen,
                           t.quality, t.caption, t.camera_id,
                           c.name AS camera_name, c.label_no AS camera_label_no,
                           e.vec::text AS vec_text,
                           1 - (e.vec <=> %s::vector) AS cos_sim,
                           tc.crop_path AS thumbnail_path
                    FROM cand
                    JOIN tracklet t ON t.id = cand.id
                    JOIN embedding e ON e.tracklet_id = t.id AND e.model_version = %s
                    JOIN camera c ON c.id = t.camera_id
                    LEFT JOIN tracklet_crop tc ON tc.tracklet_id = t.id AND tc.rank = 1
                    ORDER BY e.vec <=> %s::vector
                    LIMIT %s
                    """,
                    (
                        case_id,
                        subject_type,
                        subject_type,
                        colour_filter_off,
                        colour_key,
                        allowed_colours,
                        attr_conf_min,
                        qvec_str,
                        emb.model_version,
                        qvec_str,
                        top_k,
                    ),
                )
                candidates = cur.fetchall()
                prefilter_used = mode
                if len(candidates) >= min_candidates or mode == "off":
                    break

            # Near-duplicate collapse (same camera, within dedupe_window_s, cos_sim >= dedupe_sim)
            for row in candidates:
                row["_vec_np"] = np.asarray(json.loads(row["vec_text"]), dtype=np.float32)
            by_quality = sorted(candidates, key=lambda r: float(r["quality"] or 0.0), reverse=True)
            kept: list[dict[str, Any]] = []
            for cand_row in by_quality:
                merged_into = False
                for k_row in kept:
                    if cand_row["camera_id"] != k_row["camera_id"]:
                        continue
                    gap = max(
                        0.0,
                        (cand_row["first_seen"] - k_row["last_seen"]).total_seconds(),
                        (k_row["first_seen"] - cand_row["last_seen"]).total_seconds(),
                    )
                    if gap <= dedupe_window_s:
                        sim_pair = float(np.dot(cand_row["_vec_np"], k_row["_vec_np"]))
                        if sim_pair >= dedupe_sim:
                            k_row["_duplicates"] = k_row.get("_duplicates", 0) + 1
                            merged_into = True
                            break
                if not merged_into:
                    cand_row["_duplicates"] = 0
                    kept.append(cand_row)
            candidates = kept

            tracklet_ids = [row["tracklet_id"] for row in candidates]
            attrs_by_tid: dict[UUID, dict[str, tuple[str, float]]] = {}
            acc_by_tid: dict[UUID, list[tuple[str, float]]] = {}
            if tracklet_ids:
                cur.execute(
                    """
                    SELECT tracklet_id, key, value, confidence
                    FROM attribute
                    WHERE tracklet_id = ANY(%s)
                    """,
                    (tracklet_ids,),
                )
                for a in cur.fetchall():
                    tid = a["tracklet_id"]
                    if a["key"] == "accessories":
                        acc_by_tid.setdefault(tid, []).append((a["value"], float(a["confidence"])))
                    else:
                        attrs_by_tid.setdefault(tid, {})[a["key"]] = (a["value"], float(a["confidence"]))

            # Compute exact combined cosine similarity if both text and image exist
            raw_sims: list[float] = []
            for row in candidates:
                if q_img_vec is not None and q_txt_vec is not None:
                    v = row["_vec_np"]
                    sim = float((1.0 - text_image_mix) * np.dot(q_img_vec, v) + text_image_mix * np.dot(q_txt_vec, v))
                else:
                    sim = float(row["cos_sim"])
                row["_raw_sim"] = sim
                raw_sims.append(sim)

            min_sim = min(raw_sims) if raw_sims else 0.0
            max_sim = max(raw_sims) if raw_sims else 1.0
            span_sim = max_sim - min_sim

            scored: list[dict[str, Any]] = []
            for row in candidates:
                tid = row["tracklet_id"]
                s_emb = 1.0 if span_sim <= 1e-8 else (row["_raw_sim"] - min_sim) / span_sim

                t_attrs = attrs_by_tid.get(tid, {})
                attr_match: dict[str, Any] = {}
                s_attr: float | None = None
                if merged_attrs:
                    w_sum = 0.0
                    val_sum = 0.0
                    for k, info in merged_attrs.items():
                        src_w = 1.0 if info["source"] == "text" else 0.7
                        if k == "accessories":
                            items = acc_by_tid.get(tid, [])
                            cand_val = ",".join(i[0] for i in items) if items else None
                            cand_conf = max((i[1] for i in items), default=0.5)
                        else:
                            cand_pair = t_attrs.get(k)
                            cand_val = cand_pair[0] if cand_pair else None
                            cand_conf = cand_pair[1] if cand_pair else 0.5
                        f_score, status = _score_attribute_field(k, info["value"], cand_val, cand_conf)
                        attr_match[k] = {
                            "query": info["value"],
                            "candidate": cand_val or "unknown",
                            "status": status,
                            "score": round(f_score, 4),
                            "source": info["source"],
                        }
                        w_sum += src_w
                        val_sum += src_w * f_score
                    s_attr = (val_sum / w_sum) if w_sum > 0 else 0.0

                s_qual = float(row["quality"] or 0.0)
                active_w = weights["embedding"] + weights["quality"] + (weights["attribute"] if s_attr is not None else 0.0)
                total = (
                    weights["embedding"] * s_emb
                    + weights["quality"] * s_qual
                    + (weights["attribute"] * s_attr if s_attr is not None else 0.0)
                ) / active_w

                scored.append(
                    {
                        "tracklet_id": tid,
                        "score_total": round(float(total), 4),
                        "s_embedding": round(float(s_emb), 4),
                        "s_attribute": round(float(s_attr), 4) if s_attr is not None else None,
                        "s_spatiotemporal": None,
                        "s_quality": round(float(s_qual), 4),
                        "duplicates": int(row.get("_duplicates", 0)),
                        "details": {
                            "raw_cosine": round(row["_raw_sim"], 4),
                            "attribute_match": attr_match,
                        },
                    }
                )

            scored.sort(key=lambda x: x["score_total"], reverse=True)
            scored = scored[:final_top_n]

            snapshot = {
                "settings": cfg,
                "prefilter_mode_requested": prefilter_req,
                "prefilter_mode_used": prefilter_used,
                "embed_model": emb.model_version,
                "llm_model": llm.get_llm_client().model_version if text else None,
                "vlm_model": vlm.get_vlm_client().model_version if image_id else None,
                "text_image_mix": text_image_mix,
                "anchor_direction": body.anchor_direction,
            }

            cur.execute(
                """
                INSERT INTO search (
                    case_id, created_by, query_text, query_image_path, query_bbox,
                    subject_type, parsed_attributes, anchor_camera_id,
                    anchor_lat, anchor_lon, anchor_time, settings_snapshot, n_candidates, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'done')
                RETURNING id, created_at
                """,
                (
                    case_id,
                    user,
                    text,
                    query_image_rel,
                    Jsonb(query_bbox) if query_bbox is not None else None,
                    subject_type,
                    Jsonb(merged_attrs),
                    body.anchor_camera_id,
                    body.anchor_lat,
                    body.anchor_lon,
                    body.anchor_time,
                    Jsonb(snapshot),
                    len(candidates),
                ),
            )
            search_row = cur.fetchone()
            search_id = search_row["id"]

            for rank, item in enumerate(scored, start=1):
                cur.execute(
                    """
                    INSERT INTO search_result (
                        search_id, tracklet_id, rank, score_total,
                        s_embedding, s_attribute, s_spatiotemporal, s_quality, duplicates, details
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        search_id,
                        item["tracklet_id"],
                        rank,
                        item["score_total"],
                        item["s_embedding"],
                        item["s_attribute"],
                        item["s_spatiotemporal"],
                        item["s_quality"],
                        item["duplicates"],
                        Jsonb(item["details"]),
                    ),
                )

            db.write_audit(
                cur,
                user,
                "search",
                "search",
                search_id,
                {"case_id": str(case_id), "has_text": bool(text), "has_image": bool(image_id), "n_results": len(scored)},
            )
            conn.commit()

    return {
        "id": str(search_id),
        "case_id": str(case_id),
        "subject_type": subject_type,
        "parsed_attributes": merged_attrs,
        "n_candidates": len(candidates),
        "n_results": len(scored),
        "created_at": search_row["created_at"],
    }


@router.get("/cases/{case_id}/searches")
def list_searches(case_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.id, s.query_text, s.query_image_path, s.subject_type,
                       s.parsed_attributes, s.n_candidates, s.status, s.created_at,
                       (SELECT COUNT(*) FROM search_result sr WHERE sr.search_id = s.id) AS n_results
                FROM search s
                WHERE s.case_id = %s
                ORDER BY s.created_at DESC
                """,
                (case_id,),
            )
            return cur.fetchall()


@router.get("/searches/{search_id}")
def get_search(search_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM search WHERE id = %s", (search_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Search not found")
            return row


@router.get("/searches/{search_id}/results")
def get_search_results(search_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT sr.id, sr.rank, sr.tracklet_id, sr.score_total,
                       sr.s_embedding, sr.s_attribute, sr.s_spatiotemporal, sr.s_quality,
                       sr.details, sr.review_status, sr.duplicates,
                       t.subject_type, t.det_class, t.first_seen, t.last_seen, t.caption,
                       c.name AS camera_name, c.label_no AS camera_label_no,
                       tc.crop_path AS thumbnail_path
                FROM search_result sr
                JOIN tracklet t ON t.id = sr.tracklet_id
                JOIN camera c ON c.id = t.camera_id
                LEFT JOIN tracklet_crop tc ON tc.tracklet_id = t.id AND tc.rank = 1
                WHERE sr.search_id = %s
                ORDER BY sr.rank ASC
                """,
                (search_id,),
            )
            return cur.fetchall()
