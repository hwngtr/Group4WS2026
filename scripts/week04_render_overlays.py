"""Render the detector overlay images the Week 4 handoff manifest promises.

The handoff is the canonical recognition input, and the lab data contract lists
``images/<relative-page>`` beside ``labels/<relative-page>.txt`` and the
manifest. The label tree was produced first; this script reconstructs the
overlays from it without rerunning the detector, reusing the same YOLO row
parser and normalized-to-pixel conversion as the crop exporter.

It never overwrites an existing overlay, and it mirrors the source page paths
exactly, so ``page_id`` stays identical across images, labels and predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from nom_ocr_alt.crops import normalized_to_pixel, parse_yolo_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--output-images", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    pages = payload["pages"]
    written = 0
    boxes = 0
    for index, page in enumerate(pages, start=1):
        source = args.images_root / page["image"]
        label_path = args.labels_root / page["labels"]
        destination = args.output_images / page["image"]
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite overlay: {destination}")
        rows = parse_yolo_rows(label_path.read_text(encoding="utf-8").splitlines())
        with Image.open(source) as handle:
            image = handle.convert("RGB")
        draw = ImageDraw.Draw(image)
        width = max(2, round(min(image.width, image.height) / 250))
        for row in rows:
            x1, y1, x2, y2 = normalized_to_pixel(row.normalized_box, image.width, image.height)
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 0, 0), width=width)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, quality=90)
        written += 1
        boxes += len(rows)
        if index % 250 == 0:
            print(f"pages={index}/{len(pages)} overlays={written} boxes={boxes}", flush=True)
    print(f"pages={len(pages)} overlays={written} boxes={boxes} output={args.output_images}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
