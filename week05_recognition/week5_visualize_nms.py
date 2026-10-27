from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

IMAGE_PATH = Path(
    "/data/shared/project2026/nomnaocr/images/"
    "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.jpg"
)
INPUT_CSV = Path("runs/week5_alignment_check.csv")
OUTPUT_DIR = Path("runs/week5_nms_visual_review")

TARGET_POLYGONS = {6, 9}
NMS_THRESHOLD = 0.5


def calculate_iou(a, b):
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])

    intersection = (
        max(0, right - left) * max(0, bottom - top)
    )
    area_a = (
        max(0, a["x2"] - a["x1"])
        * max(0, a["y2"] - a["y1"])
    )
    area_b = (
        max(0, b["x2"] - b["x1"])
        * max(0, b["y2"] - b["y1"])
    )
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def apply_nms(boxes, threshold):
    candidates = sorted(
        boxes,
        key=lambda box: box["confidence"],
        reverse=True,
    )
    kept = []

    while candidates:
        current = candidates.pop(0)
        kept.append(current)

        candidates = [
            box for box in candidates
            if calculate_iou(current, box) <= threshold
        ]

    return kept


def load_font(size=10):
    font_path = Path(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default()


def draw_boxes(image, boxes, title, font):
    result = image.copy()
    draw = ImageDraw.Draw(result)

    for box in boxes:
        x1, y1 = box["x1"], box["y1"]
        x2, y2 = box["x2"], box["y2"]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=1,
        )

        label = f'{box["box_id"]}:{box["confidence"]:.2f}'
        draw.text(
            (max(0, x1), max(0, y1 - 12)),
            label,
            fill="yellow",
            font=font,
            stroke_width=1,
            stroke_fill="black",
        )

    draw.rectangle(
        (0, 0, result.width, 16),
        fill="black",
    )
    draw.text((3, 1), title, fill="white", font=font)

    return result


def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"CSV not found: {INPUT_CSV}")

    with Image.open(IMAGE_PATH) as source:
        original = source.convert("RGB")

    with INPUT_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    font = load_font()

    for polygon_index in sorted(TARGET_POLYGONS):
        boxes = []

        for row in rows:
            if int(row["polygon_index"]) != polygon_index:
                continue

            boxes.append({
                "box_id": int(row["box_id"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "confidence": float(row["confidence"]),
            })

        kept = apply_nms(boxes, NMS_THRESHOLD)
        kept_ids = {box["box_id"] for box in kept}
        removed = [
            box for box in boxes
            if box["box_id"] not in kept_ids
        ]

        before = draw_boxes(
            original,
            boxes,
            f"BEFORE NMS: {len(boxes)} boxes",
            font,
        )
        after = draw_boxes(
            original,
            kept,
            f"AFTER NMS: {len(kept)} boxes",
            font,
        )

        combined = Image.new(
            "RGB",
            (original.width * 2, original.height),
            "white",
        )
        combined.paste(before, (0, 0))
        combined.paste(after, (original.width, 0))

        combined = combined.resize(
            (combined.width * 3, combined.height * 3)
        )

        output_path = (
            OUTPUT_DIR
            / f"polygon_{polygon_index}_nms_comparison.jpg"
        )
        combined.save(output_path, quality=95)

        print(f"\nPolygon {polygon_index}")
        print(f"Original boxes: {len(boxes)}")
        print(f"Boxes after NMS: {len(kept)}")
        print(
            "Removed IDs:",
            sorted(box["box_id"] for box in removed),
        )
        print(f"Saved image: {output_path}")

    print("\nDone. Original prediction files were not changed.")


if __name__ == "__main__":
    main()
