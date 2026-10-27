import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/data/projectg4/nom-ocr-project")
IMAGE_ROOT = Path("/data/shared/project2026/nomnaocr/images")

IMAGE = IMAGE_ROOT / "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.jpg"

LINE_LABEL = (
    ROOT / "datasets/nomnaocr/line_labels/"
    "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.txt"
)

PRED_ROOT = (
    ROOT / "runs/detect/runs/g4_week5_recognition/"
    "detector_predictions_unique"
)

MANIFEST = PRED_ROOT / "prediction_manifest.tsv"
OUTPUT = ROOT / "runs/week5_polygons_6_9.jpg"

with MANIFEST.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

matches = [
    row for row in rows
    if Path(row["image_path"]).resolve() == IMAGE.resolve()
]

if len(matches) != 1:
    raise RuntimeError(f"Expected one image, found {len(matches)}")

pred_file = PRED_ROOT / "labels" / matches[0]["label_file"]

im = Image.open(IMAGE).convert("RGB")
W, H = im.size

# Read all predicted boxes.
predictions = []

for idx, line in enumerate(
    pred_file.read_text(encoding="utf-8").splitlines(), 1
):
    fields = line.split()

    if len(fields) < 5:
        continue

    cls, xc, yc, bw, bh = map(float, fields[:5])

    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H

    predictions.append((idx, x1, y1, x2, y2))

# Read line polygons.
polygons = []

for line in LINE_LABEL.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue

    fields = line.split(",", 8)

    if len(fields) != 9:
        continue

    coords = list(map(float, fields[:8]))
    points = list(zip(coords[0::2], coords[1::2]))

    polygons.append((points, fields[8]))

# Inspect polygon 6 and polygon 9.
for polygon_id in (6, 9):
    points, text = polygons[polygon_id - 1]

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    # Crop with a margin.
    margin = 40
    left = max(0, int(min(xs)) - margin)
    top = max(0, int(min(ys)) - margin)
    right = min(W, int(max(xs)) + margin)
    bottom = min(H, int(max(ys)) + margin)

    crop = im.crop((left, top, right, bottom))

    # Enlarge the crop for easier inspection.
    scale = 3
    crop = crop.resize((crop.width * scale, crop.height * scale))

    draw = ImageDraw.Draw(crop)

    for idx, x1, y1, x2, y2 in predictions:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # Point-in-polygon check using Shapely.
        from shapely.geometry import Point, Polygon

        if Polygon(points).covers(Point(cx, cy)):
            coords = (
                (x1 - left) * scale,
                (y1 - top) * scale,
                (x2 - left) * scale,
                (y2 - top) * scale,
            )

            draw.rectangle(coords, outline="red", width=2)
            draw.text((coords[0], coords[1]), str(idx), fill="yellow")

    output = ROOT / "runs" / f"week5_polygon_{polygon_id}.jpg"
    crop.save(output)
    print(f"Polygon {polygon_id}: {text}")
    print(f"Saved: {output}")
