import base64
import json
from typing import Any

import httpx

import config
import vocab

SYSTEM_PROMPT = (
    "Describe only what is clearly visible in this cropped surveillance image. "
    "Answer 'unknown' rather than guessing. Ignore the background. "
    "There is one main subject per image. Respond with JSON only."
)


class VlmClient:
    model_version: str = "base"

    def extract(
        self,
        crop_jpeg: bytes,
        subject_type: str,
        det_class: str,
        enable_soft_biometrics: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError


def _parse_keep_alive(val: str) -> int | str:
    try:
        return int(val)
    except ValueError:
        return val


def _extract_json_dict(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response is not a JSON object")
    return parsed


class OllamaVlmClient(VlmClient):
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.VLM_MODEL
        if not self.model:
            raise RuntimeError("VLM_MODEL is not configured in .env")
        self.model_version = f"ollama:{self.model}"
        self.keep_alive = _parse_keep_alive(config.OLLAMA_KEEP_ALIVE)
        self._client = httpx.Client(timeout=120.0)

    def _chat(self, prompt: str, img_b64: str, fmt: dict | str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": fmt,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": 256, "num_ctx": 2048},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt, "images": [img_b64]},
            ],
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        return _extract_json_dict(content)

    def extract(
        self,
        crop_jpeg: bytes,
        subject_type: str,
        det_class: str,
        enable_soft_biometrics: bool = False,
    ) -> dict[str, Any]:
        img_b64 = base64.b64encode(crop_jpeg).decode("ascii")
        schema = vocab.build_vlm_json_schema(subject_type, enable_soft_biometrics)
        prompt = (
            f"Subject type: {subject_type} (detector hint: {det_class}). "
            f"Extract the visible attributes matching this JSON schema:\n{json.dumps(schema)}"
        )

        # Try structured JSON-schema format first (Section 6.3)
        try:
            raw = self._chat(prompt, img_b64, schema)
            return vocab.validate_vlm_output(raw, subject_type, enable_soft_biometrics)
        except Exception as schema_exc:
            last_exc: Exception = schema_exc

        # Fallback: plain JSON mode with up to 2 retries
        for _ in range(2):
            try:
                raw = self._chat(prompt, img_b64, "json")
                return vocab.validate_vlm_output(raw, subject_type, enable_soft_biometrics)
            except Exception as exc:
                last_exc = exc

        raise RuntimeError(f"VLM extraction failed: {last_exc}") from last_exc


def get_vlm_client() -> VlmClient:
    return OllamaVlmClient()

