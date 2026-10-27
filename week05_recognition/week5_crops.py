#!/usr/bin/env python3
"""Create character crops and a manifest from normalized YOLO predictions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pad", type=int, default=2)
    args = parser.parse_args()

    images = {
        path.stem: path
        for path in args.images.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    args.output.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    missing_images = 0
    with args.manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["page", "box_index", "crop", "x1", "y1", "x2", "y2", "confidence"])

        for label_path in sorted(args.labels.glob("*.txt")):
            image_path = images.get(label_path.stem)
            if image_path is None:
                missing_images += 1
                continue

            page_dir = args.output / label_path.stem
            page_dir.mkdir(exist_ok=True)
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                width, height = image.size
                for index, raw_line in enumerate(label_path.read_text().splitlines()):
                    fields = raw_line.split()
                    if len(fields) < 5:
                        continue
                    _, xc, yc, bw, bh = fields[:5]
                    confidence = fields[5] if len(fields) >= 6 else ""
                    xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
                    x1 = max(0, int((xc - bw / 2) * width) - args.pad)
                    y1 = max(0, int((yc - bh / 2) * height) - args.pad)
                    x2 = min(width, int((xc + bw / 2) * width) + args.pad)
                    y2 = min(height, int((yc + bh / 2) * height) + args.pad)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop_path = page_dir / f"box_{index:04d}.jpg"
                    image.crop((x1, y1, x2, y2)).save(crop_path, quality=90)
                    writer.writerow([label_path.stem, index, str(crop_path), x1, y1, x2, y2, confidence])
                    total += 1

    print({"crops": total, "missing_images": missing_images, "output": str(args.output)})


if __name__ == "__main__":
    main()
