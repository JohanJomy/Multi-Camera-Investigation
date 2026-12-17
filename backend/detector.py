from dataclasses import dataclass
from typing import Any
import numpy as np

import config


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    conf: float


class Detector:
    model_version: str = "base"

    def detect(self, frame_bgr: np.ndarray) -> list[Det]:
        raise NotImplementedError


class RtDetrDetector(Detector):
    def __init__(self, weights: str | None = None):
        self.weights = weights or config.DETECTOR_WEIGHTS
        self.model_version = f"rtdetr:{self.weights}"
        self._model: Any = None
        self.device: str = "cpu"

    def _load(self):
        if self._model is None:
            import torch
            from ultralytics import RTDETR

            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._model = RTDETR(self.weights)
        return self._model

    def release_cache(self) -> None:
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

    def detect(self, frame_bgr: np.ndarray) -> list[Det]:
        model = self._load()
        results = model.predict(frame_bgr, device=self.device, verbose=False)
        if not results:
            return []

        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        dets: list[Det] = []
        for (x1, y1, x2, y2), cls_id, conf in zip(xyxy_list, cls_list, conf_list):
            cls_name = str(names.get(int(cls_id), str(int(cls_id))))
            dets.append(
                Det(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    cls=cls_name,
                    conf=float(conf),
                )
            )
        return dets


_detector_instance: RtDetrDetector | None = None


def get_detector() -> Detector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = RtDetrDetector()
    return _detector_instance

