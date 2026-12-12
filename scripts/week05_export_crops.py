"""Export one page of detector boxes as unlabeled recognizer crops.

Implements the Week 5/6 crop contract: one RGB PNG per detector row plus a
`manifest.json` and `manifest.tsv` recording the box id, class, optional
confidence, normalized box, pixel box, expanded crop box, and crop path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from nom_ocr_alt.crops import (
    crop_record,
    expanded_square_crop,
    normalized_to_pixel,
    parse_yolo_rows,
    write_manifest,
)


def _contact_sheet(crops: list[tuple[int, Image.Image]], destination: Path, cell: int = 96) -> None:
    columns = 10
    rows = (len(crops) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell, max(rows, 1) * (cell + 12)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (box_id, crop) in enumerate(crops):
        column, row = index % columns, index // columns
        sheet.paste(crop.resize((cell, cell), Image.Resampling.BILINEAR), (column * cell, row * (cell + 12)))
        draw.text((column * cell + 2, row * (cell + 12) + cell), str(box_id), fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-image", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True, help="Root the page path is relative to")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1.2)
    parser.add_argument("--contact-sheet", type=Path, default=None)
    args = parser.parse_args()

    page_id = args.page_image.absolute().relative_to(args.source_root.absolute()).with_suffix("").as_posix()
    rows = parse_yolo_rows(args.labels.read_text(encoding="utf-8").splitlines())
    with Image.open(args.page_image) as handle:
        page = handle.convert("RGB")

    page_dir = args.output_dir / page_id
    records = []
    crops = []
    for row in rows:
        pixel_box = normalized_to_pixel(row.normalized_box, page.width, page.height)
        box = expanded_square_crop(pixel_box, page.width, page.height, scale=args.scale)
        relative_crop = f"crops/{row.box_id:06d}.png"
        crop = page.crop(box.expanded_box)
        crops.append((row.box_id, crop))
        records.append(crop_record(page_id, row, box, relative_crop))

    write_manifest(page_dir, records)
    crop_dir = page_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for row, (_, crop) in zip(rows, crops):
        crop.save(crop_dir / f"{row.box_id:06d}.png", format="PNG")
    if args.contact_sheet is not None:
        _contact_sheet(crops, args.contact_sheet)

    print(f"page_id={page_id}")
    print(f"page_size={page.width}x{page.height}")
    print(f"boxes={len(records)}")
    print(f"empty_labels={1 if not records else 0}")
    print(f"output={page_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
