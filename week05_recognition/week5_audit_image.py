import csv
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("/data/projectg4/nom-ocr-project")
IMAGE_ROOT = Path("/data/shared/project2026/nomnaocr/images")

IMAGE = IMAGE_ROOT / "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.jpg"
LINE_LABEL = ROOT / "datasets/nomnaocr/line_labels/DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.txt"

PRED_ROOT = (
    ROOT / "runs/detect/runs/g4_week5_recognition"
    / "detector_predictions_unique"
)
MANIFEST = PRED_ROOT / "prediction_manifest.tsv"
OUTPUT = ROOT / "runs/g4_week5_recognition_audit_III_1a.jpg"

# Check that the required files exist.
for path in (IMAGE, LINE_LABEL, MANIFEST):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

# Find the prediction label for the exact image path.
with MANIFEST.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

matches = [
    row for row in rows
    if Path(row["image_path"]).resolve() == IMAGE.resolve()
]

if len(matches) != 1:
    raise RuntimeError(
        f"Expected exactly one manifest entry, found {len(matches)}"
    )

pred_file = PRED_ROOT / "labels" / matches[0]["label_file"]

if not pred_file.is_file():
    raise FileNotFoundError(f"Prediction file not found: {pred_file}")

im = Image.open(IMAGE).convert("RGB")
draw = ImageDraw.Draw(im)
W, H = im.size

# Draw ground-truth text polygons in green.
for line in LINE_LABEL.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue

    fields = line.split(",", 8)
    if len(fields) != 9:
        continue

    coords = list(map(float, fields[:8]))
    points = list(zip(coords[0::2], coords[1::2]))
    text = fields[8]

    draw.line(points + [points[0]], fill="lime", width=2)
    draw.text((points[0][0], points[0][1]), f"GT: {len(text)} chars", fill="lime")

# Draw predicted character boxes in red.
pred_count = 0

for line in pred_file.read_text(encoding="utf-8").splitlines():
    fields = line.split()
    if len(fields) < 5:
        continue

    _, xc, yc, bw, bh = map(float, fields[:5])

    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H

    pred_count += 1
    draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
    draw.text((x1, y1), str(pred_count), fill="red")

im.save(OUTPUT)

print("Image:", IMAGE)
print("Prediction boxes:", pred_count)
print("Saved audit image:", OUTPUT)
