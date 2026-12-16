import shutil
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

import config


def _passes_gate(
    det: dict,
    frame_w: int,
    frame_h: int,
    min_w: float,
    min_h: float,
    edge_margin: float,
    min_conf: float,
    relax: bool = False,
) -> bool:
    if float(det["det_conf"]) < min_conf:
        return False

    x1, y1, x2, y2 = float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"])
    w = x2 - x1
    h = y2 - y1

    if relax:
        return w >= min_w * 0.5 and h >= min_h * 0.5

    if x1 < edge_margin or y1 < edge_margin or x2 > frame_w - edge_margin or y2 > frame_h - edge_margin:
        return False
    return w >= min_w and h >= min_h


def score_detection_crop(frame_bgr: np.ndarray, det: dict, subject_type: str) -> tuple[float, float, int]:
    """Return (quality, sharpness, area_px) for a detection crop."""
    h_img, w_img = frame_bgr.shape[:2]
    ix1 = max(0, int(round(float(det["x1"]))))
    iy1 = max(0, int(round(float(det["y1"]))))
    ix2 = min(w_img, int(round(float(det["x2"]))))
    iy2 = min(h_img, int(round(float(det["y2"]))))

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0, 0

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_norm = min(1.0, sharpness / 150.0)

    area_px = (ix2 - ix1) * (iy2 - iy1)
    area_ref = (96 * 192) if subject_type == "person" else (128 * 128)
    size_norm = min(1.0, area_px / float(area_ref))

    quality = float(det["det_conf"]) * sharp_norm * size_norm
    return quality, sharpness, area_px


def extract_padded_crop(
    frame_bgr: np.ndarray,
    det: dict,
    crop_padding: float,
) -> np.ndarray:
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"])
    w = x2 - x1
    h = y2 - y1
    px = w * crop_padding
    py = h * crop_padding

    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(w_img, int(round(x2 + px)))
    iy2 = min(h_img, int(round(y2 + py)))

    return frame_bgr[iy1:iy2, ix1:ix2]


def save_crop_image(crop_bgr: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop_bgr)


def save_padded_crop(
    frame_bgr: np.ndarray,
    det: dict,
    out_path: Path,
    crop_padding: float,
) -> None:
    crop = extract_padded_crop(frame_bgr, det, crop_padding)
    save_crop_image(crop, out_path)


def clear_video_crops(video_id: UUID) -> None:
    crop_dir = config.DATA_DIR / "crops" / str(video_id)
    if crop_dir.exists():
        shutil.rmtree(crop_dir, ignore_errors=True)

