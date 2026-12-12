from __future__ import annotations

"""Geometry and label conversion helpers for character detection."""

from collections.abc import Iterable, Sequence


def pixel_box_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert an xyxy pixel box to normalized YOLO center and size values."""
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got width={width}, height={height}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"box must have positive area, got ({x1}, {y1}, {x2}, {y2})")
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError(
            f"box ({x1}, {y1}, {x2}, {y2}) is outside image bounds {width}x{height}"
        )
    return (
        (x1 + x2) / (2 * width),
        (y1 + y2) / (2 * height),
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def convert_label_lines(lines: Iterable[str], width: int, height: int) -> list[str]:
    """Convert raw character label lines to YOLO detection label lines."""
    rows: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"expected 5 fields in label row: {line!r}")
        try:
            x1, y1, x2, y2 = (float(value) for value in fields[1:])
        except ValueError as exc:
            raise ValueError(f"invalid numeric values in label row: {line!r}") from exc
        x_center, y_center, box_width, box_height = pixel_box_to_yolo(
            x1, y1, x2, y2, width, height
        )
        rows.append(
            f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return rows


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the intersection over union for two xyxy boxes."""
    if len(a) != 4 or len(b) != 4:
        raise ValueError(f"boxes must have 4 values, got {a!r} and {b!r}")
    ax1, ay1, ax2, ay2 = (float(value) for value in a)
    bx1, by1, bx2, by2 = (float(value) for value in b)
    intersection_width = min(ax2, bx2) - max(ax1, bx1)
    intersection_height = min(ay2, by2) - max(ay1, by1)
    if intersection_width <= 0 or intersection_height <= 0:
        return 0.0
    intersection = intersection_width * intersection_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def collapse_class_lines(lines: Iterable[str]) -> list[str]:
    """Rewrite multi-identity YOLO label rows to the single class 0, coordinates unchanged."""
    rows: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"expected 5 fields in label row: {line!r}")
        rows.append("0 " + " ".join(fields[1:]))
    return rows


def nakagawa_relative_image(row: str) -> str:
    """Normalize a Nakagawa manifest row to a path relative to its images folder."""
    relative = row.strip().replace("\\", "/")
    while relative.startswith("./"):
        relative = relative[2:]
    for prefix in ("yolo_data/images/", "yolo_data/", "images/"):
        if relative.startswith(prefix):
            return relative[len(prefix):]
    return relative
