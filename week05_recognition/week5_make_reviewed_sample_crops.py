import csv
import math
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "runs/week5_alignment_check.csv"
OUT = ROOT / "runs/week5_reviewed_sample_crops"
IMAGE_OUT = OUT / "images"
IMAGE_OUT.mkdir(parents=True, exist_ok=True)

GT = {
    6: "各帝一方焉奈史籍闕於紀載而事實出於傳",
    9: "陳太宗始命學士黎文休重修自趙武帝以下至",
}

# Box IDs for each ground-truth character, in reading order.
# Multi-box groups are manually combined into one crop.
BOX_PLAN = {
    6: [
        [77], [74], [156, 144, 154], [4],
        [68], [53], [15], [16], [66], [29],
        [34], [107], [36], [49], [20], [7], [82], [119],
    ],
    9: [
        [79], [139], [145], [40], [126], [98], [9],
        [26], [131], [85], [147], [115], [102], [90],
        [100], [57], [54], [142], [146],
    ],
}

DECISIONS = {
    (6, 3): "union of thin detections 156,144,154 for 一",
    (6, 4): "kept higher-confidence box 4; excluded duplicate 151",
    (9, 2): "kept higher-confidence box 139; excluded 149",
    (9, 3): "kept higher-confidence box 145; excluded 148",
    (9, 11): "kept box 147; excluded thin low-confidence box 153",
}


def load_font(size):
    candidates = [
        Path.home() / ".local/share/fonts/NomNaTong/NomNaTong-Regular.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        try:
            if path.exists():
                return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    rows_by_polygon = defaultdict(dict)
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            polygon = int(row["polygon_index"])
            if polygon in BOX_PLAN:
                rows_by_polygon[polygon][int(row["box_id"])] = row

    manifest_path = OUT / "manifest.tsv"
    report = {}
    crop_records = defaultdict(list)

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "crop_path", "image_path", "polygon_index",
            "character_index", "character", "box_ids", "confidences",
            "x1", "y1", "x2", "y2", "decision",
        ])

        for polygon, gt_text in GT.items():
            plan = BOX_PLAN[polygon]

            if len(gt_text) != len(plan):
                raise ValueError(
                    f"Polygon {polygon}: GT has {len(gt_text)} chars "
                    f"but plan has {len(plan)} entries"
                )

            box_map = rows_by_polygon[polygon]
            image_paths = {
                box_map[box_id]["image_path"]
                for group in plan for box_id in group
                if box_id in box_map
            }
            if len(image_paths) != 1:
                raise RuntimeError(
                    f"Polygon {polygon}: expected one image, got {image_paths}"
                )

            image_path = Path(next(iter(image_paths)))
            if not image_path.exists():
                raise FileNotFoundError(image_path)
            source = Image.open(image_path).convert("RGB")

            for char_index, (character, group) in enumerate(
                zip(gt_text, plan), start=1
            ):
                missing_ids = [box_id for box_id in group if box_id not in box_map]
                if missing_ids:
                    raise KeyError(
                        f"Polygon {polygon}: boxes missing from CSV: {missing_ids}"
                    )

                selected = [box_map[box_id] for box_id in group]
                x1 = min(float(r["x1"]) for r in selected)
                y1 = min(float(r["y1"]) for r in selected)
                x2 = max(float(r["x2"]) for r in selected)
                y2 = max(float(r["y2"]) for r in selected)

                # Padding helps preserve a little surrounding context.
                pad = 4
                left = max(0, math.floor(x1 - pad))
                top = max(0, math.floor(y1 - pad))
                right = min(source.width, math.ceil(x2 + pad))
                bottom = min(source.height, math.ceil(y2 + pad))
                crop = source.crop((left, top, right, bottom))

                filename = f"polygon_{polygon}_char_{char_index:02d}.png"
                crop_path = IMAGE_OUT / filename
                crop.save(crop_path)

                decision = DECISIONS.get(
                    (polygon, char_index),
                    "single selected detector box; provisional visual alignment",
                )
                confidences = ";".join(
                    f"{float(r['confidence']):.4f}" for r in selected
                )

                writer.writerow([
                    str(crop_path.relative_to(ROOT)),
                    str(image_path),
                    polygon,
                    char_index,
                    character,
                    ";".join(map(str, group)),
                    confidences,
                    round(x1, 3), round(y1, 3),
                    round(x2, 3), round(y2, 3),
                    decision,
                ])

                crop_records[polygon].append(
                    (char_index, character, crop.copy(), group)
                )

            report[polygon] = {
                "ground_truth_characters": len(gt_text),
                "crops_created": len(plan),
                "source_image": str(image_path),
            }

    # Create contact sheets to visually verify labels against crops.
    for polygon, records in crop_records.items():
        cols = 6
        tile_w, tile_h = 175, 155
        header_h = 55
        total_rows = math.ceil(len(records) / cols)

        sheet = Image.new(
            "RGB",
            (cols * tile_w, header_h + total_rows * tile_h),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (12, 12),
            f"Polygon {polygon}: reviewed sample crops "
            f"({len(records)} characters)",
            fill="black",
            font=load_font(22),
        )

        for i, (char_index, char, crop, box_ids) in enumerate(records):
            x = (i % cols) * tile_w
            y = header_h + (i // cols) * tile_h

            draw.rectangle(
                (x + 1, y + 1, x + tile_w - 2, y + tile_h - 2),
                outline="#cccccc",
            )
            draw.text(
                (x + 8, y + 6),
                f"{char_index}. {char} | box {','.join(map(str, box_ids))}",
                fill="black",
                font=load_font(16),
            )

            crop.thumbnail((tile_w - 18, tile_h - 42))
            px = x + (tile_w - crop.width) // 2
            py = y + 34 + (tile_h - 42 - crop.height) // 2
            sheet.paste(crop, (px, py))

        output = OUT / f"polygon_{polygon}_contact_sheet.jpg"
        sheet.save(output, quality=95)
        print(f"Contact sheet: {output}")

    print("\nManifest:", manifest_path)
    print("Report:")
    for polygon, values in report.items():
        print(f"  Polygon {polygon}: {values}")
    print("\nThese are manually aligned samples, not full-dataset output.")


if __name__ == "__main__":
    main()
