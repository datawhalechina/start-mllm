"""Strict GUI box parsing and offline scoring, no model dependencies."""
import json
import re


def parse_box(raw):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    try:
        box = json.loads(text)
    except ValueError:
        return None
    while isinstance(box, list) and len(box) == 1:
        box = box[0]
    if isinstance(box, dict):
        box = box.get("bbox_2d")
    if not isinstance(box, list) or len(box) != 4:
        return None
    if any(type(v) not in (int, float) or not 0 <= v <= 1000 for v in box):
        return None
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return [v * 1000 for v in box] if max(box) <= 1 else box


def _iou_1000(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
