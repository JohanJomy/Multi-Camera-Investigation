import re
from typing import Any

COLOUR_PALETTE = [
    "black", "white", "grey", "silver", "red", "orange", "yellow",
    "green", "blue", "purple", "pink", "brown", "beige", "multicolour", "unknown",
]

_COLOUR_NEIGHBOUR_PAIRS = [
    ("red", "pink"),
    ("red", "orange"),
    ("red", "brown"),
    ("orange", "yellow"),
    ("orange", "brown"),
    ("blue", "purple"),
    ("pink", "purple"),
    ("black", "grey"),
    ("grey", "silver"),
    ("grey", "white"),
    ("silver", "white"),
    ("white", "beige"),
    ("beige", "brown"),
    ("beige", "yellow"),
]

COLOUR_NEIGHBOURS: dict[str, set[str]] = {c: {c} for c in COLOUR_PALETTE}
for _a, _b in _COLOUR_NEIGHBOUR_PAIRS:
    COLOUR_NEIGHBOURS[_a].add(_b)
    COLOUR_NEIGHBOURS[_b].add(_a)

PERSON_ACCESSORIES = [
    "backpack", "shoulder_bag", "handbag", "luggage", "id_lanyard",
    "cap_hat", "helmet", "glasses", "mask", "umbrella", "scarf_dupatta",
]

PERSON_ENUMS: dict[str, list[str]] = {
    "upper_clothing_type": [
        "t_shirt", "shirt", "hoodie", "jacket", "sweater", "kurta",
        "saree", "dress", "uniform", "sleeveless", "other", "unknown",
    ],
    "upper_clothing_colour": COLOUR_PALETTE,
    "lower_clothing_type": [
        "jeans", "trousers", "shorts", "skirt", "mundu_lungi",
        "salwar_churidar", "leggings", "other", "unknown",
    ],
    "lower_clothing_colour": COLOUR_PALETTE,
    "clothing_pattern": ["solid", "striped", "checked", "printed", "unknown"],
    "footwear_type": ["shoes", "sandals", "barefoot", "unknown"],
    "activity": ["walking", "standing", "running", "sitting", "riding", "unknown"],
    "hair": ["short", "long", "bald", "covered", "unknown"],
    "facial_hair": ["none", "beard", "moustache", "stubble", "unknown"],
    "mask": ["yes", "no", "unknown"],
    "specs": ["yes", "no", "unknown"],
    "phone": ["yes", "no", "unknown"],
}

SOFT_BIOMETRIC_ENUMS: dict[str, list[str]] = {
    "apparent_age_group": ["child", "adult", "elderly", "unknown"],
    "apparent_gender": ["male", "female", "unknown"],
}

VEHICLE_ENUMS: dict[str, list[str]] = {
    "vehicle_type": [
        "hatchback", "sedan", "suv", "van", "bus", "truck",
        "motorcycle", "scooter", "auto_rickshaw", "bicycle", "other", "unknown",
    ],
    "vehicle_role": [
        "private", "taxi_cab", "delivery", "goods_carrier", "school_bus", "emergency", "unknown",
    ],
    "colour": COLOUR_PALETTE,
    "view": [
        "front", "rear", "side", "front_three_quarter", "rear_three_quarter", "unknown",
    ],
    "rider_helmet": ["true", "false", "unknown"],
}


def build_vlm_json_schema(subject_type: str, enable_soft_biometrics: bool = False) -> dict[str, Any]:
    if subject_type == "person":
        props: dict[str, Any] = {
            k: {"type": "string", "enum": v}
            for k, v in PERSON_ENUMS.items()
        }
        props["accessories"] = {
            "type": "array",
            "items": {"type": "string", "enum": PERSON_ACCESSORIES},
        }
        if enable_soft_biometrics:
            for k, v in SOFT_BIOMETRIC_ENUMS.items():
                props[k] = {"type": "string", "enum": v}
        props["caption"] = {"type": "string"}
        return {
            "type": "object",
            "properties": props,
            "required": list(props.keys()),
            "additionalProperties": False,
        }

    props = {
        k: {"type": "string", "enum": v}
        for k, v in VEHICLE_ENUMS.items()
    }
    props["headlights_on"] = {"type": "boolean"}
    props["plate_visible"] = {"type": "boolean"}
    props["plate_number"] = {"type": "string"}
    props["distinguishing_marks"] = {"type": "string"}
    props["caption"] = {"type": "string"}
    return {
        "type": "object",
        "properties": props,
        "required": [
            "vehicle_type", "vehicle_role", "colour", "view",
            "headlights_on", "rider_helmet", "plate_visible", "plate_number", "caption",
        ],
        "additionalProperties": False,
    }


def validate_vlm_output(
    raw: dict[str, Any],
    subject_type: str,
    enable_soft_biometrics: bool = False,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}

    cleaned: dict[str, Any] = {}
    if subject_type == "person":
        enums = dict(PERSON_ENUMS)
        if enable_soft_biometrics:
            enums.update(SOFT_BIOMETRIC_ENUMS)
        for key, allowed in enums.items():
            val = raw.get(key, "unknown")
            if isinstance(val, bool) and "yes" in allowed and "no" in allowed:
                val = "yes" if val else "no"
            cleaned[key] = val if isinstance(val, str) and val in allowed else "unknown"

        acc_raw = raw.get("accessories", [])
        if isinstance(acc_raw, list):
            seen: list[str] = []
            for item in acc_raw:
                if isinstance(item, str) and item in PERSON_ACCESSORIES and item not in seen:
                    seen.append(item)
            cleaned["accessories"] = seen
        else:
            cleaned["accessories"] = []

        cap = raw.get("caption", "")
        cleaned["caption"] = str(cap).strip()[:160] if isinstance(cap, str) else ""
        return cleaned

    for key, allowed in VEHICLE_ENUMS.items():
        val = raw.get(key, "unknown")
        if isinstance(val, bool) and key == "rider_helmet":
            val = "true" if val else "false"
        cleaned[key] = val if isinstance(val, str) and val in allowed else "unknown"

    hl = raw.get("headlights_on")
    if isinstance(hl, bool):
        cleaned["headlights_on"] = hl
    elif isinstance(hl, str) and hl.lower() in ("true", "false"):
        cleaned["headlights_on"] = hl.lower() == "true"
    else:
        cleaned["headlights_on"] = False

    pv = raw.get("plate_visible")
    if isinstance(pv, bool):
        cleaned["plate_visible"] = pv
    elif isinstance(pv, str) and pv.lower() in ("true", "false"):
        cleaned["plate_visible"] = pv.lower() == "true"
    else:
        cleaned["plate_visible"] = False

    pn = raw.get("plate_number", "")
    if cleaned["plate_visible"] and isinstance(pn, str):
        pn_clean = re.sub(r"[^A-Z0-9]", "", pn.strip().upper())[:16]
        cleaned["plate_number"] = pn_clean if pn_clean and pn_clean != "UNKNOWN" else "unknown"
    else:
        cleaned["plate_number"] = "unknown"

    dm = raw.get("distinguishing_marks", "")
    cleaned["distinguishing_marks"] = str(dm).strip()[:60] if isinstance(dm, str) else ""

    cap = raw.get("caption", "")
    cleaned["caption"] = str(cap).strip()[:160] if isinstance(cap, str) else ""
    return cleaned


def unknown_record(subject_type: str, enable_soft_biometrics: bool = False) -> dict[str, Any]:
    return validate_vlm_output({}, subject_type, enable_soft_biometrics=enable_soft_biometrics)

