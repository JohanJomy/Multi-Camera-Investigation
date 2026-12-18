from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from psycopg.types.json import Jsonb
from pydantic import BaseModel

import auth
import db

router = APIRouter(prefix="/api", tags=["settings"])

COCO_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
]

SETTING_META: dict[str, dict[str, Any]] = {
    "sample_fps": {
        "default": 5,
        "group": "RT-DETR",
        "label": "Sample FPS (frames per second)",
        "description": "Frames per second of footage sent to the RT-DETR detector.",
        "type": "number",
        "min": 1,
        "max": 30,
        "step": 1,
    },
    "det_conf": {
        "default": 0.40,
        "group": "RT-DETR",
        "label": "Detector Confidence Threshold",
        "description": "Minimum RT-DETR confidence score to keep a detection.",
        "type": "number",
        "min": 0.05,
        "max": 0.95,
        "step": 0.05,
    },
    "det_classes": {
        "default": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        "group": "RT-DETR",
        "label": "Detected Classes",
        "description": "COCO classes kept during detection.",
        "type": "multiselect",
        "options": COCO_CLASSES,
    },
    "track_high_thresh": {
        "default": 0.35,
        "group": "ByteTrack",
        "label": "Track High Threshold",
        "description": "High-confidence detection threshold for primary tracklet association.",
        "type": "number",
        "min": 0.05,
        "max": 0.95,
        "step": 0.05,
    },
    "track_low_thresh": {
        "default": 0.1,
        "group": "ByteTrack",
        "label": "Track Low Threshold",
        "description": "Low-confidence detection threshold for second-stage tracklet association.",
        "type": "number",
        "min": 0.01,
        "max": 0.95,
        "step": 0.01,
    },
    "new_track_thresh": {
        "default": 0.4,
        "group": "ByteTrack",
        "label": "New Track Threshold",
        "description": "Minimum confidence required to start a new tracklet.",
        "type": "number",
        "min": 0.05,
        "max": 0.95,
        "step": 0.05,
    },
    "track_buffer_frames": {
        "default": 10,
        "group": "ByteTrack",
        "label": "Track Buffer (sampled frames)",
        "description": "Sampled frames to keep a lost tracklet before dropping it.",
        "type": "number",
        "min": 1,
        "max": 60,
        "step": 1,
    },
    "min_tracklet_len": {
        "default": 2,
        "group": "ByteTrack",
        "label": "Minimum Tracklet Length (frames)",
        "description": "Minimum sampled frames required to keep a tracklet.",
        "type": "number",
        "min": 1,
        "max": 30,
        "step": 1,
    },
    "crops_per_tracklet": {
        "default": 2,
        "group": "Crop Selection",
        "label": "Crops Per Tracklet",
        "description": "Top-quality crops saved per tracklet.",
        "type": "number",
        "min": 1,
        "max": 10,
        "step": 1,
    },
    "crop_min_conf": {
        "default": 0.5,
        "group": "Crop Selection",
        "label": "Crop Minimum Confidence",
        "description": "Minimum detector confidence required for a crop.",
        "type": "number",
        "min": 0.1,
        "max": 0.95,
        "step": 0.05,
    },
    "enable_soft_biometrics": {
        "default": False,
        "group": "VLM",
        "label": "Enable Soft Biometrics",
        "description": "Request apparent age group and apparent gender from the VLM (appearance-based guess).",
        "type": "bool",
    },
    "prefilter_mode": {
        "default": "relaxed",
        "group": "Retrieval",
        "label": "Pre-filter Mode",
        "description": "Main colour pre-filter before vector search: strict, relaxed, or off.",
        "type": "text",
    },
    "attr_conf_min": {
        "default": 0.5,
        "group": "Retrieval",
        "label": "Min Attribute Confidence",
        "description": "Minimum attribute vote confidence required for strict/relaxed pre-filtering.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "min_candidates": {
        "default": 20,
        "group": "Retrieval",
        "label": "Auto-Relax Min Candidates",
        "description": "If fewer than this many candidates survive pre-filtering, automatically relax to the next mode.",
        "type": "number",
        "min": 1,
        "max": 100,
        "step": 1,
    },
    "vector_top_k": {
        "default": 300,
        "group": "Retrieval",
        "label": "Vector Top-K",
        "description": "Maximum candidates kept after CLIP pgvector similarity search.",
        "type": "number",
        "min": 10,
        "max": 500,
        "step": 10,
    },
    "final_top_n": {
        "default": 50,
        "group": "Retrieval",
        "label": "Final Top-N Results",
        "description": "Maximum ranked results stored and displayed per search.",
        "type": "number",
        "min": 5,
        "max": 200,
        "step": 5,
    },
    "text_image_mix": {
        "default": 0.3,
        "group": "Retrieval",
        "label": "Text/Image Mix",
        "description": "Weight of CLIP text similarity when both text and reference image are provided.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "dedupe_window_s": {
        "default": 5,
        "group": "Retrieval",
        "label": "Dedupe Window (s)",
        "description": "Merge near-duplicate tracklets on the same camera within this many seconds.",
        "type": "number",
        "min": 0,
        "max": 60,
        "step": 1,
    },
    "dedupe_sim": {
        "default": 0.92,
        "group": "Retrieval",
        "label": "Dedupe Cosine Threshold",
        "description": "Minimum CLIP cosine similarity to merge near-duplicate tracklets.",
        "type": "number",
        "min": 0.5,
        "max": 1.0,
        "step": 0.01,
    },
    "w_text_embedding": {
        "default": 0.3,
        "group": "Ranking (Text)",
        "label": "Embedding Weight",
        "description": "Weight of CLIP embedding similarity for text-only queries.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "w_text_attribute": {
        "default": 0.5,
        "group": "Ranking (Text)",
        "label": "Attribute Weight",
        "description": "Weight of VLM attribute matching for text-only queries.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "w_text_quality": {
        "default": 0.1,
        "group": "Ranking (Text)",
        "label": "Quality Weight",
        "description": "Weight of tracklet crop quality for text-only queries.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "w_image_embedding": {
        "default": 0.5,
        "group": "Ranking (Image)",
        "label": "Embedding Weight",
        "description": "Weight of CLIP embedding similarity when a reference image is given.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "w_image_attribute": {
        "default": 0.3,
        "group": "Ranking (Image)",
        "label": "Attribute Weight",
        "description": "Weight of VLM attribute matching when a reference image is given.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "w_image_quality": {
        "default": 0.1,
        "group": "Ranking (Image)",
        "label": "Quality Weight",
        "description": "Weight of tracklet crop quality when a reference image is given.",
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
}


def get_default_values() -> dict[str, Any]:
    return {k: v["default"] for k, v in SETTING_META.items()}


def resolve_settings(case_id: UUID | None) -> dict[str, Any]:
    resolved = get_default_values()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT key, value FROM settings WHERE case_id IS NULL")
            for row in cur.fetchall():
                if row["key"] in resolved:
                    resolved[row["key"]] = row["value"]

            if case_id is not None:
                cur.execute(
                    "SELECT key, value FROM settings WHERE case_id = %s",
                    (case_id,),
                )
                for row in cur.fetchall():
                    if row["key"] in resolved:
                        resolved[row["key"]] = row["value"]
    return resolved


class SettingsUpdate(BaseModel):
    settings: dict[str, Any]


@router.get("/settings/defaults")
def get_defaults(user: str = Depends(auth.require_user)):
    return SETTING_META


@router.get("/cases/{case_id}/settings")
def get_case_settings(case_id: UUID, user: str = Depends(auth.require_user)):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE id = %s", (case_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Case not found")
    return {"values": resolve_settings(case_id), "meta": SETTING_META}


@router.put("/cases/{case_id}/settings")
def update_case_settings(
    case_id: UUID,
    body: SettingsUpdate,
    user: str = Depends(auth.require_user),
):
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE id = %s", (case_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Case not found")

            for key, value in body.settings.items():
                if key not in SETTING_META:
                    raise HTTPException(status_code=400, detail=f"Unknown setting: {key}")
                cur.execute(
                    """
                    INSERT INTO settings (case_id, key, value, updated_at)
                    VALUES (%s, %s, %s, now())
                    ON CONFLICT (case_id, key)
                    DO UPDATE SET value = EXCLUDED.value, updated_at = now()
                    """,
                    (case_id, key, Jsonb(value)),
                )
            db.write_audit(cur, user, "settings_update", "case", case_id, body.settings)
        conn.commit()
    return {"values": resolve_settings(case_id), "meta": SETTING_META}

