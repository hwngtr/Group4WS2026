from pathlib import Path
import csv

from PIL import Image, ImageDraw, ImageFont


IMAGE_PATH = Path(
    "/data/shared/project2026/nomnaocr/images/"
    "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.jpg"
)

CSV_PATH = Path("runs/week5_alignment_check.csv")
OUTPUT_DIR = Path("runs/week5_visual_review")

TARGET_POLYGONS = {6, 9}


def load_font(size=12):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]

    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()


def main():
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    with Image.open(IMAGE_PATH) as source:
        original = source.convert("RGB")

    draw = ImageDraw.Draw(original)
    font = load_font(12)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    for polygon_index in sorted(TARGET_POLYGONS):
        selected = [
            row for row in rows
            if int(row["polygon_index"]) == polygon_index
        ]

        image = original.copy()
        draw = ImageDraw.Draw(image)

        for row in selected:
            box_id = int(row["box_id"])

            x1 = float(row["x1"])
            y1 = float(row["y1"])
            x2 = float(row["x2"])
            y2 = float(row["y2"])

            confidence = row.get("confidence", "")
            confidence_text = (
                f"{float(confidence):.2f}"
                if confidence not in ("", "None")
                else "NA"
            )

            # Draw every predicted box in red.
            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=1,
            )

            # Label each box with its prediction ID.
            label = f"{box_id}:{confidence_text}"

            label_x = max(0, min(x1, image.width - 1))
            label_y = max(0, min(y1 - 13, image.height - 12))

            draw.text(
                (label_x, label_y),
                label,
                fill="yellow",
                font=font,
                stroke_width=1,
                stroke_fill="black",
            )

        output_path = (
            OUTPUT_DIR / f"polygon_{polygon_index}_review.jpg"
        )

        # Enlarge the image for visual inspection.
        scale = 3
        enlarged = image.resize(
            (image.width * scale, image.height * scale)
        )

        enlarged.save(output_path, quality=95)

        print(f"Saved: {output_path}")
        print(f"Polygon {polygon_index}: {len(selected)} boxes")

    print("\nReview images created.")
    print("Red rectangles = predicted bounding boxes.")
    print("Labels = box ID : confidence.")


if __name__ == "__main__":
    main()
