from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from detector import Det


@dataclass
class TrackedDet:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    conf: float
    track_key: int


class _DetResults:
    """Minimal NumPy-backed wrapper matching Ultralytics BYTETracker's expected input."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls_ids: np.ndarray):
        self.xywh = xywh
        self.conf = conf
        self.cls = cls_ids

    def __getitem__(self, mask: np.ndarray) -> "_DetResults":
        return _DetResults(self.xywh[mask], self.conf[mask], self.cls[mask])

    def __len__(self) -> int:
        return len(self.conf)


class Tracker:
    def update(self, dets: list[Det], frame_idx: int) -> list[TrackedDet]:
        raise NotImplementedError


class ByteTrackTracker(Tracker):
    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 10,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
    ):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self._tracker = BYTETracker(args)

    def update(self, dets: list[Det], frame_idx: int) -> list[TrackedDet]:
        if not dets:
            empty = _DetResults(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
            self._tracker.update(empty)
            return []

        cls_to_id: dict[str, int] = {}
        id_to_cls: dict[int, str] = {}
        xywh_rows: list[list[float]] = []
        conf_rows: list[float] = []
        cls_rows: list[float] = []

        for d in dets:
            if d.cls not in cls_to_id:
                cid = len(cls_to_id)
                cls_to_id[d.cls] = cid
                id_to_cls[cid] = d.cls
            w = max(0.0, d.x2 - d.x1)
            h = max(0.0, d.y2 - d.y1)
            cx = d.x1 + w / 2.0
            cy = d.y1 + h / 2.0
            xywh_rows.append([cx, cy, w, h])
            conf_rows.append(d.conf)
            cls_rows.append(float(cls_to_id[d.cls]))

        results = _DetResults(
            np.asarray(xywh_rows, dtype=np.float32),
            np.asarray(conf_rows, dtype=np.float32),
            np.asarray(cls_rows, dtype=np.float32),
        )
        tracks = self._tracker.update(results)
        if tracks is None or len(tracks) == 0:
            return []

        out: list[TrackedDet] = []
        for row in tracks:
            x1, y1, x2, y2, track_id, score, cls_id, idx = row[:8]
            det_idx = int(idx)
            orig = dets[det_idx] if 0 <= det_idx < len(dets) else None
            cls_name = orig.cls if orig is not None else id_to_cls.get(int(cls_id), "unknown")
            out.append(
                TrackedDet(
                    x1=float(orig.x1 if orig is not None else x1),
                    y1=float(orig.y1 if orig is not None else y1),
                    x2=float(orig.x2 if orig is not None else x2),
                    y2=float(orig.y2 if orig is not None else y2),
                    cls=cls_name,
                    conf=float(orig.conf if orig is not None else score),
                    track_key=int(track_id),
                )
            )
        return out

