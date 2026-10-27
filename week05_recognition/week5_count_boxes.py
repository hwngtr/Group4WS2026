import csv
from pathlib import Path

from shapely.geometry import Polygon, box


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


# Find the prediction file associated with this exact image.
with MANIFEST.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

matches = [
    row for row in rows
    if Path(row["image_path"]).resolve() == IMAGE.resolve()
]

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one prediction entry, found {len(matches)}"
    )

pred_file = PRED_ROOT / "labels" / matches[0]["label_file"]


# Read image dimensions.
from PIL import Image

with Image.open(IMAGE) as im:
    W, H = im.size


# Read character predictions and convert to pixel coordinates.
predictions = []

for line in pred_file.read_text(encoding="utf-8").splitlines():
    fields = line.split()

    if len(fields) < 5:
        continue

    cls, xc, yc, bw, bh = map(float, fields[:5])

    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H

    predictions.append(box(x1, y1, x2, y2))


# Read text polygons and count predictions whose centers lie inside.
total_chars = 0
total_boxes = 0

for i, line in enumerate(
    LINE_LABEL.read_text(encoding="utf-8").splitlines(), 1
):
    if not line.strip():
        continue

    fields = line.split(",", 8)

    if len(fields) != 9:
        print(f"Polygon {i}: invalid label format")
        continue

    coords = list(map(float, fields[:8]))
    text = fields[8]

    polygon = Polygon(list(zip(coords[0::2], coords[1::2])))

    inside = []

    for j, pred in enumerate(predictions, 1):
        center = pred.centroid

        if polygon.covers(center):
            inside.append(j)

    char_count = len(text)
    box_count = len(inside)

    total_chars += char_count
    total_boxes += box_count

    print(
    f"\nPolygon {i}: chars={char_count}, "
    f"boxes={box_count}, difference={box_count - char_count}"
)
print("Text:", text)
print("Prediction box IDs:", inside)

print(f"\nTotal characters: {total_chars}")
print(f"Total boxes assigned to polygons: {total_boxes}")
print(f"Predicted boxes in image: {len(predictions)}")
