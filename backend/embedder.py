import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import config


class Embedder:
    model_version: str = "base"

    def image(self, crops: list[Any]) -> np.ndarray:
        raise NotImplementedError

    def text(self, text: str) -> np.ndarray:
        raise NotImplementedError


def _to_pil(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, (str, Path)):
        return Image.open(item).convert("RGB")
    if isinstance(item, (bytes, bytearray)):
        return Image.open(io.BytesIO(item)).convert("RGB")
    if isinstance(item, np.ndarray):
        # Assume OpenCV BGR ndarray
        rgb = cv2.cvtColor(item, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    raise TypeError(f"Unsupported crop input type: {type(item)}")


class OpenClipEmbedder(Embedder):
    def __init__(self, model_name: str | None = None, pretrained: str | None = None):
        self.model_name = model_name or config.EMBED_MODEL
        self.pretrained = pretrained or config.EMBED_PRETRAINED
        self.model_version = f"clip-{self.model_name.lower()}@{self.pretrained}"
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self.device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import open_clip
        import torch

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    def image(self, crops: list[Any]) -> np.ndarray:
        if not crops:
            return np.empty((0, config.EMBED_DIM), dtype=np.float32)
        import torch

        self._load()
        tensors = torch.stack([self._preprocess(_to_pil(c)) for c in crops]).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(tensors)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def text(self, text: str) -> np.ndarray:
        import torch

        self._load()
        tokens = self._tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)


_embedder_instance: OpenClipEmbedder | None = None


def get_embedder() -> Embedder:
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = OpenClipEmbedder()
    return _embedder_instance

