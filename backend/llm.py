import json
from typing import Any
import httpx
import config
import vocab


class LlmClient:
    model_version: str = "base"

    def parse_query(self, text: str) -> dict[str, Any]:
        raise NotImplementedError

    def explain(self, facts: dict[str, Any]) -> str:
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
        raise ValueError("LLM response is not a JSON object")
    return parsed


def _build_query_schema() -> dict[str, Any]:
    attr_props: dict[str, Any] = {}
    for k, allowed in vocab.PERSON_ENUMS.items():
        attr_props[k] = {"type": "string", "enum": [v for v in allowed if v != "unknown"]}
    for k, allowed in vocab.VEHICLE_ENUMS.items():
        if k not in attr_props:
            attr_props[k] = {"type": "string", "enum": [v for v in allowed if v != "unknown"]}
    attr_props["accessories"] = {
        "type": "array",
        "items": {"type": "string", "enum": vocab.PERSON_ACCESSORIES},
    }
    attr_props["headlights_on"] = {"type": "boolean"}
    attr_props["plate_visible"] = {"type": "boolean"}
    attr_props["plate_number"] = {"type": "string"}

    return {
        "type": "object",
        "properties": {
            "subject_type": {"type": "string", "enum": ["person", "vehicle"]},
            "attributes": {
                "type": "object",
                "properties": attr_props,
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }


def validate_parsed_query(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate LLM-parsed query against vocab.py; drop invalid or unknown fields."""
    if not isinstance(raw, dict):
        return {"attributes": {}}

    result: dict[str, Any] = {}
    stype = raw.get("subject_type")
    if isinstance(stype, str) and stype in ("person", "vehicle"):
        result["subject_type"] = stype

    all_enums: dict[str, list[str]] = {}
    all_enums.update(vocab.PERSON_ENUMS)
    all_enums.update(vocab.VEHICLE_ENUMS)

    raw_attrs = raw.get("attributes")
    if not isinstance(raw_attrs, dict):
        raw_attrs = {}

    cleaned_attrs: dict[str, Any] = {}
    for key, val in raw_attrs.items():
        if key in all_enums:
            allowed = all_enums[key]
            if isinstance(val, bool) and "yes" in allowed and "no" in allowed:
                val = "yes" if val else "no"
            elif isinstance(val, bool) and "true" in allowed and "false" in allowed:
                val = "true" if val else "false"
            if isinstance(val, str) and val in allowed and val != "unknown":
                cleaned_attrs[key] = val
        elif key == "accessories" and isinstance(val, list):
            items = [x for x in val if isinstance(x, str) and x in vocab.PERSON_ACCESSORIES]
            if items:
                cleaned_attrs["accessories"] = list(dict.fromkeys(items))
        elif key in ("headlights_on", "plate_visible") and isinstance(val, bool):
            cleaned_attrs[key] = val
        elif key == "plate_number" and isinstance(val, str):
            plate = "".join(ch for ch in val.upper() if ch.isalnum())[:16]
            if plate and plate != "UNKNOWN":
                cleaned_attrs["plate_number"] = plate

    # Infer subject_type if omitted but unambiguous attributes are present
    if "subject_type" not in result and cleaned_attrs:
        person_only = set(vocab.PERSON_ENUMS.keys()) | {"accessories"}
        vehicle_only = set(vocab.VEHICLE_ENUMS.keys()) | {"headlights_on", "plate_visible", "plate_number"}
        keys = set(cleaned_attrs.keys())
        if keys & person_only and not (keys & vehicle_only):
            result["subject_type"] = "person"
        elif keys & vehicle_only and not (keys & person_only):
            result["subject_type"] = "vehicle"

    # Filter attributes to match subject_type (never mix person and vehicle fields)
    person_keys = set(vocab.PERSON_ENUMS.keys()) | {"accessories"}
    vehicle_keys = set(vocab.VEHICLE_ENUMS.keys()) | {"headlights_on", "plate_visible", "plate_number"}
    if result.get("subject_type") == "person":
        cleaned_attrs = {k: v for k, v in cleaned_attrs.items() if k in person_keys}
    elif result.get("subject_type") == "vehicle":
        cleaned_attrs = {k: v for k, v in cleaned_attrs.items() if k in vehicle_keys}

    result["attributes"] = cleaned_attrs
    return result


class OllamaLlmClient(LlmClient):
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.LLM_MODEL
        if not self.model:
            raise RuntimeError("LLM_MODEL / VLM_MODEL is not configured in .env")
        self.model_version = f"ollama:{self.model}"
        self.keep_alive = _parse_keep_alive(config.OLLAMA_KEEP_ALIVE)
        self._client = httpx.Client(timeout=120.0)

    def _chat(self, system_prompt: str, user_prompt: str, fmt: dict | str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": fmt,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": 256, "num_ctx": 2048},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        return _extract_json_dict(content)

    def parse_query(self, text: str) -> dict[str, Any]:
        schema = _build_query_schema()
        system_prompt = (
            "Extract ONLY the attributes explicitly stated in the user's search query into JSON.\n"
            "Rules:\n"
            "1. Output {\"subject_type\": \"person\"|\"vehicle\", \"attributes\": {...}}.\n"
            "2. Include ONLY fields directly mentioned in the text. NEVER guess or include unmentioned fields.\n"
            "3. Map synonyms: maroon->red, tee->t_shirt, bag/rucksack->backpack, lungi->mundu_lungi, "
            "two-wheeler/bike->motorcycle, specs/eyeglasses->specs:'yes', mask->mask:'yes', phone->phone:'yes'.\n"
            "4. Example: Query 'red hoodie and black backpack' -> "
            "{\"subject_type\": \"person\", \"attributes\": {\"upper_clothing_type\": \"hoodie\", "
            "\"upper_clothing_colour\": \"red\", \"accessories\": [\"backpack\"]}}.\n"
            f"Allowed keys and values:\n{json.dumps(schema['properties']['attributes']['properties'])}"
        )
        user_prompt = f"Query: {text}"
        try:
            raw = self._chat(system_prompt, user_prompt, "json")
            return validate_parsed_query(raw)
        except Exception:
            try:
                raw = self._chat(system_prompt, user_prompt, schema)
                return validate_parsed_query(raw)
            except Exception:
                return {"attributes": {}}

    def explain(self, facts: dict[str, Any]) -> str:
        return ""


def get_llm_client() -> LlmClient:
    return OllamaLlmClient()
