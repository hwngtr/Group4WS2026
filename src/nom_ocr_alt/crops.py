"""YOLO row parsing, crop geometry, and crop manifest helpers."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Sequence


@dataclass(frozen=True)
class DetectorRow:
    """One detector label row.

    Attributes:
        box_id: Zero-based index among non-blank label rows.
        class_id: Detector class identifier.
        normalized_box: Normalized center x, center y, width, and height.
        confidence: Optional detector confidence.
    """

    box_id: int
    class_id: int
    normalized_box: tuple[float, float, float, float]
    confidence: float | None


@dataclass(frozen=True)
class CropBox:
    """Pixel bounds and dimensions for a detector crop."""

    pixel_box: tuple[int, int, int, int]
    expanded_box: tuple[int, int, int, int]
    crop_width: int
    crop_height: int


def parse_yolo_rows(lines: Iterable[str]) -> list[DetectorRow]:
    """Parse five- or six-field normalized YOLO rows.

    Blank lines are ignored; errors identify their one-based physical line number.

    Args:
        lines: Text lines from a detector label file.

    Returns:
        Parsed rows, with IDs assigned among non-blank rows.

    Raises:
        ValueError: If any non-blank row is malformed or outside normalized bounds.
    """
    rows: list[DetectorRow] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) not in (5, 6):
            raise ValueError(f"line {line_number}: expected 5 or 6 fields, got {len(fields)}")
        try:
            class_value = float(fields[0])
            values = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"line {line_number}: non-numeric value") from exc
        if not math.isfinite(class_value) or not class_value.is_integer():
            raise ValueError(f"line {line_number}: class_id must be an integer")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError(f"line {line_number}: values must be finite and in [0, 1]")
        xc, yc, box_width, box_height = values[:4]
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"line {line_number}: box width and height must be positive")
        rows.append(DetectorRow(
            box_id=len(rows),
            class_id=int(class_value),
            normalized_box=(xc, yc, box_width, box_height),
            confidence=values[4] if len(values) == 5 else None,
        ))
    return rows


def normalized_to_pixel(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert normalized center and size values to clipped integer xyxy pixels.

    Lower edges use ``floor`` and upper edges use ``ceil`` before clamping to the
    image bounds, ensuring fractional source pixels are included. A 1e-9 tolerance
    absorbs binary floating-point representation error so that an exact pixel
    boundary such as ``0.45 * 800`` stays at 360 instead of falling to 359.

    Args:
        box: Normalized center x, center y, width, and height.
        width: Page width in pixels.
        height: Page height in pixels.

    Returns:
        Clipped ``(x1, y1, x2, y2)`` integer pixel coordinates.
    """
    if width <= 0 or height <= 0:
        raise ValueError("page width and height must be positive")
    xc, yc, box_width, box_height = box
    tolerance = 1e-9
    x1 = math.floor((xc - box_width / 2) * width + tolerance)
    y1 = math.floor((yc - box_height / 2) * height + tolerance)
    x2 = math.ceil((xc + box_width / 2) * width - tolerance)
    y2 = math.ceil((yc + box_height / 2) * height - tolerance)
    return (min(width, max(0, x1)), min(height, max(0, y1)),
            min(width, max(0, x2)), min(height, max(0, y2)))


def expanded_square_crop(
    pixel_box: tuple[int, int, int, int], width: int, height: int, scale: float = 1.2
) -> CropBox:
    """Expand a pixel box to a centered square and clip it to the page.

    The requested square has side ``scale * max(box width, box height)``.
    Bounds are rounded outward with floor for the lower edges and ceil for the
    upper edges; clipping can make an edge crop smaller and non-square.

    Args:
        pixel_box: Source ``(x1, y1, x2, y2)`` pixel box.
        width: Page width in pixels.
        height: Page height in pixels.
        scale: Expansion multiplier for the larger source-box dimension.

    Returns:
        Crop geometry including both boxes and clipped crop dimensions.
    """
    if width <= 0 or height <= 0 or scale <= 0 or not math.isfinite(scale):
        raise ValueError("page dimensions and scale must be positive and finite")
    x1, y1, x2, y2 = pixel_box
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        raise ValueError("pixel_box must have positive width and height")
    side = scale * max(box_width, box_height)
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    ex1 = max(0, math.floor(center_x - side / 2))
    ey1 = max(0, math.floor(center_y - side / 2))
    ex2 = min(width, math.ceil(center_x + side / 2))
    ey2 = min(height, math.ceil(center_y + side / 2))
    return CropBox(pixel_box, (ex1, ey1, ex2, ey2), ex2 - ex1, ey2 - ey1)


def crop_record(page_id: str, row: DetectorRow, box: CropBox, crop_path: str) -> dict:
    """Build a JSON-serializable record for one saved crop."""
    return {
        "page_id": page_id,
        "box_id": row.box_id,
        "class_id": row.class_id,
        "confidence": row.confidence,
        "normalized_box": list(row.normalized_box),
        "pixel_box": list(box.pixel_box),
        "expanded_box": list(box.expanded_box),
        "crop_width": box.crop_width,
        "crop_height": box.crop_height,
        "crop_path": crop_path,
    }


def write_manifest(directory: Path, records: Sequence[dict]) -> None:
    """Write JSON and TSV crop manifests, guarding against conflicting reruns.

    Args:
        directory: Destination directory, created if needed.
        records: Crop records for a single page.

    Raises:
        FileExistsError: If an existing JSON manifest has a different page ID
            or crop count.
    """
    directory.mkdir(parents=True, exist_ok=True)
    page_id = records[0]["page_id"] if records else None
    json_path = directory / "manifest.json"
    if json_path.exists():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        if existing.get("page_id") != page_id or len(existing.get("crops", [])) != len(records):
            raise FileExistsError(f"conflicting manifest exists: {json_path}")
    payload = {"page_id": page_id, "crops": list(records)}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["box_id", "class_id", "confidence", "normalized_box", "pixel_box",
               "expanded_box", "crop_width", "crop_height", "crop_path"]
    with (directory / "manifest.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for record in records:
            output = {key: record.get(key) for key in columns}
            for key in ("normalized_box", "pixel_box", "expanded_box"):
                output[key] = " ".join(str(value) for value in record[key])
            if output["confidence"] is None:
                output["confidence"] = ""
            writer.writerow(output)
