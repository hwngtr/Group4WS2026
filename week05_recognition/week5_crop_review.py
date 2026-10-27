import csv
import math
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

CSV_PATH = Path("runs/week5_alignment_check.csv")
OUT_DIR = Path("runs/week5_crop_review")
FONT_PATH = Path.home() / ".local/share/fonts/NomNaTong/NomNaTong-Regular.ttf"

OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_font(path, size):
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()

font = load_font(FONT_PATH, 20)
small_font = load_font(FONT_PATH, 15)
gt_font = load_font(FONT_PATH, 21)

groups = defaultdict(list)

with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        polygon = int(row["polygon_index"])
        if polygon not in (6, 9):
            continue
        groups[(row["image_path"], polygon)].append(row)

if not groups:
    raise RuntimeError(f"No polygon 6/9 records found in {CSV_PATH}")

for (image_path, polygon), rows in groups.items():
    rows.sort(key=lambda r: (float(r["center_y"]), float(r["center_x"])))

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    original = Image.open(image_path).convert("RGB")
    gt_text = rows[0]["ground_truth_text"]

    columns = 5
    tile_w, tile_h = 210, 175
    header_h = 100
    row_count = math.ceil(len(rows) / columns)

    sheet = Image.new(
        "RGB",
        (columns * tile_w, header_h + row_count * tile_h),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    draw.text(
        (15, 8),
        f"Polygon {polygon} | {len(rows)} predicted boxes | "
        f"GT characters: {len(gt_text)}",
        font=font,
        fill="black",
    )
    draw.text(
        (15, 38),
        f"Ground truth: {gt_text}",
        font=gt_font,
        fill="black",
    )
    draw.text(
        (15, 70),
        "Sorted by vertical center; character labels NOT assigned",
        font=small_font,
        fill="gray",
    )

    for index, row in enumerate(rows):
        box_id = row["box_id"]
        conf = float(row["confidence"])
        cx, cy = float(row["center_x"]), float(row["center_y"])

        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])

        # Add a small margin around each predicted box.
        pad = 2
        left = max(0, math.floor(x1 - pad))
        top = max(0, math.floor(y1 - pad))
        right = min(original.width, math.ceil(x2 + pad))
        bottom = min(original.height, math.ceil(y2 + pad))

        crop = original.crop((left, top, right, bottom))

        # Enlarge while preserving the crop's aspect ratio.
        max_crop_w, max_crop_h = 112, 105
        scale = min(
            max_crop_w / max(1, crop.width),
            max_crop_h / max(1, crop.height),
        )
        crop = crop.resize(
            (
                max(1, round(crop.width * scale)),
                max(1, round(crop.height * scale)),
        ))

        col = index % columns
        row_idx = index // columns
        tile_x = col * tile_w
        tile_y = header_h + row_idx * tile_h

        draw.rectangle(
            (tile_x + 2, tile_y + 2,
             tile_x + tile_w - 3, tile_y + tile_h - 3),
            outline="#cccccc",
        )
        draw.text(
            (tile_x + 8, tile_y + 7),
            f"ID {box_id} | conf {conf:.3f}",
            font=small_font,
            fill="black",
        )
        draw.text(
            (tile_x + 8, tile_y + 29),
            f"center_y={cy:.1f}",
            font=small_font,
            fill="black",
        )

        crop_x = tile_x + (tile_w - crop.width) // 2
        crop_y = tile_y + 57 + (max_crop_h - crop.height) // 2
        sheet.paste(crop, (crop_x, crop_y))

    output = OUT_DIR / f"polygon_{polygon}_crop_review.jpg"
    sheet.save(output, quality=95)
    print(f"Saved: {output} ({len(rows)} boxes)")

print("\nDone. Open the JPG files in VS Code Explorer.")
