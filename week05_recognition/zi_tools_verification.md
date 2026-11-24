import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1.2)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(args.image)

    if not args.labels.is_file():
        raise FileNotFoundError(args.labels)

    if args.scale < 1:
        raise ValueError("Scale must be >= 1")

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    width, height = image.size

    # Read detector predictions.
    detections = []

    for box_id, line in enumerate(
        args.labels.read_text(encoding="utf-8").splitlines()
    ):
        fields = line.split()

        if not fields:
            continue

        if len(fields) not in (5, 6):
            raise ValueError(f"Invalid YOLO box: {line}")

        class_id = int(fields[0])
        xc, yc, bw, bh = map(float, fields[1:5])

        confidence = (
            float(fields[5]) if len(fields) == 6 else None
        )

        if bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid box size: {box_id}")

        detections.append(
            (box_id, class_id, xc, yc, bw, bh, confidence)
        )

    if not detections:
        raise RuntimeError("No detector boxes found")

    # Do not overwrite an existing export.
    args.output.mkdir(parents=True, exist_ok=False)

    crop_dir = args.output / "crops"
    crop_dir.mkdir()

    records = []

    for box_id, class_id, xc, yc, bw, bh, conf in detections:

        # Convert normalized YOLO coordinates to pixels.
        cx = xc * width
        cy = yc * height

        box_w = bw * width
        box_h = bh * height

        pixel_box = [
            cx - box_w / 2,
            cy - box_h / 2,
            cx + box_w / 2,
            cy + box_h / 2,
        ]

        # Square crop with scale 1.2.
        requested_side = math.ceil(
            args.scale * max(box_w, box_h)
        )

        side = max(
            1, min(requested_side, width, height)
        )

        left = round(cx - side / 2)
        top = round(cy - side / 2)

        # Shift the square inside the page boundaries.
        left = max(0, min(left, width - side))
        top = max(0, min(top, height - side))

        right = left + side
        bottom = top + side

        crop_box = [left, top, right, bottom]

        crop = image.crop(tuple(crop_box))

        crop_path = crop_dir / f"box_{box_id:04d}.png"
        crop.save(crop_path, format="PNG")

        records.append({
            "box_id": box_id,
            "detector_class_id": class_id,
            "source_image": str(args.image.resolve()),
            "source_label": str(args.labels.resolve()),
            "crop_path": str(crop_path.resolve()),
            "normalized_box": {
                "xc": xc,
                "yc": yc,
                "width": bw,
                "height": bh,
            },
            "pixel_box": pixel_box,
            "crop_box": crop_box,
            "crop_width": crop.width,
            "crop_height": crop.height,
            "scale": args.scale,
            "boundary_limited": side < requested_side,
            "confidence": conf,
        })

    # Save manifest without character or IDS labels.
    manifest = {
        "source_image": str(args.image.resolve()),
        "source_label": str(args.labels.resolve()),
        "image_size": [width, height],
        "scale": args.scale,
        "total_detections": len(detections),
        "total_crops": len(records),
        "crops": records,
    }

    manifest_path = args.output / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8",
    )

    # Create contact sheet.
    cols = 10
    cell_w = 120
    cell_h = 145

    rows = math.ceil(len(records) / cols)

    sheet = Image.new(
        "RGB",
        (cols * cell_w, rows * cell_h),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(records):

        with Image.open(record["crop_path"]) as source:
            crop = source.convert("RGB")

        # Enlarge thumbnails for visual inspection only.
        preview = crop.resize(
            (100, 100),
            Image.Resampling.LANCZOS,
        )

        x = (index % cols) * cell_w
        y = (index // cols) * cell_h

        sheet.paste(preview, (x + 10, y + 5))

        draw.rectangle(
            (x, y, x + cell_w - 1, y + cell_h - 1),
            outline="lightgray",
        )

        draw.text(
            (x + 8, y + 108),
            f"Box {record['box_id']}",
            fill="black",
        )

        confidence = record["confidence"]

        draw.text(
            (x + 8, y + 122),
            f"Conf: {confidence:.3f}"
            if confidence is not None
            else "Conf: N/A",
            fill="black",
        )

    contact_path = args.output / "contact_sheet.png"
    sheet.save(contact_path)

    print("===== CROP EXPORT RESULT =====")
    print("Image size:", width, "x", height)
    print("Detector boxes:", len(detections))
    print("Exported crops:", len(records))
    print("Scale:", args.scale)
    print("Format: RGB PNG")
    print("Character labels: NONE")
    print("IDS labels: NONE")
    print("Manifest:", manifest_path)
    print("Contact sheet:", contact_path)
    print("Output:", args.output)


if __name__ == "__main__":
    main()
