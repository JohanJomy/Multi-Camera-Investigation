from collections import Counter
from typing import Any

import vocab


def vote_attributes(
    crop_outputs: list[dict[str, Any]],
    subject_type: str,
    enable_soft_biometrics: bool = False,
) -> tuple[list[tuple[str, str, float]], str]:
    """Aggregate per-crop validated VLM outputs into (attribute_rows, best_caption)."""
    n_crops = len(crop_outputs)
    if n_crops == 0:
        return [], ""

    rows: list[tuple[str, str, float]] = []

    if subject_type == "person":
        scalar_keys = list(vocab.PERSON_ENUMS.keys())
        if enable_soft_biometrics:
            scalar_keys.extend(vocab.SOFT_BIOMETRIC_ENUMS.keys())
    else:
        scalar_keys = list(vocab.VEHICLE_ENUMS.keys()) + ["headlights_on", "plate_visible", "plate_number"]

    for key in scalar_keys:
        vals: list[str] = []
        for out in crop_outputs:
            v = out.get(key, "unknown")
            if isinstance(v, bool):
                v = "true" if v else "false"
            vals.append(str(v))

        non_unknown = [v for v in vals if v != "unknown"]
        pool = non_unknown if non_unknown else vals
        winner, votes = Counter(pool).most_common(1)[0]
        conf = 0.5 if n_crops == 1 else (votes / float(n_crops))
        rows.append((key, winner, round(conf, 4)))

    if subject_type == "person":
        acc_counts: Counter[str] = Counter()
        for out in crop_outputs:
            for item in out.get("accessories", []):
                acc_counts[item] += 1
        for item, count in sorted(acc_counts.items()):
            if count >= n_crops / 2.0:
                conf = 0.5 if n_crops == 1 else (count / float(n_crops))
                rows.append(("accessories", item, round(conf, 4)))

    caption = ""
    for out in crop_outputs:
        c = (out.get("caption") or "").strip()
        if c:
            caption = c[:160]
            break

    return rows, caption

