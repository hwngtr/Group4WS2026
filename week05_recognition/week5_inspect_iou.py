import csv
from pathlib import Path

from PIL import Image
from shapely.geometry import Point, Polygon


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


def calculate_iou(a, b):
    """Calculate IoU between two bounding boxes."""

    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    intersection = iw * ih

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# --------------------------------------------------
# 1. Find prediction file for the exact image
# --------------------------------------------------

with MANIFEST.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

matches = [
    row
    for row in rows
    if Path(row["image_path"]).resolve() == IMAGE.resolve()
]

if len(matches) != 1:
    raise RuntimeError(
        f"Expected exactly one manifest entry, found {len(matches)}"
    )

pred_file = PRED_ROOT / "labels" / matches[0]["label_file"]

if not IMAGE.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

if not LINE_LABEL.is_file():
    raise FileNotFoundError(f"Line label not found: {LINE_LABEL}")

if not pred_file.is_file():
    raise FileNotFoundError(f"Prediction file not found: {pred_file}")


# --------------------------------------------------
# 2. Read image dimensions
# --------------------------------------------------

with Image.open(IMAGE) as im:
    W, H = im.size

print(f"Image size: {W} x {H}")


# --------------------------------------------------
# 3. Read predicted bounding boxes and confidence
# --------------------------------------------------

predictions = []

for idx, line in enumerate(
    pred_file.read_text(encoding="utf-8").splitlines(), 1
):
    fields = line.split()

    if len(fields) < 5:
        continue

    cls, xc, yc, bw, bh = map(float, fields[:5])

    # Confidence is available when the prediction file has 6 columns.
    confidence = float(fields[5]) if len(fields) > 5 else None

    # Convert normalized YOLO coordinates to pixel coordinates.
    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H

    predictions.append({
        "id": idx,
        "class": int(cls),
        "box": (x1, y1, x2, y2),
        "center": ((x1 + x2) / 2, (y1 + y2) / 2),
        "confidence": confidence,
    })

print(f"Total predicted boxes: {len(predictions)}")


# --------------------------------------------------
# 4. Read text polygons
# --------------------------------------------------

polygons = []

for line in LINE_LABEL.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue

    fields = line.split(",", 8)

    if len(fields) != 9:
        continue

    coords = list(map(float, fields[:8]))
    points = list(zip(coords[0::2], coords[1::2]))

    polygons.append({
        "polygon": Polygon(points),
        "text": fields[8],
    })


# --------------------------------------------------
# 5. Inspect Polygon 6 and Polygon 9
# --------------------------------------------------

for polygon_id in (6, 9):

    item = polygons[polygon_id - 1]
    polygon = item["polygon"]

    inside = [
        p
        for p in predictions
        if polygon.covers(Point(*p["center"]))
    ]

    # Sort from top to bottom, then left to right.
    inside.sort(key=lambda p: (p["center"][1], p["center"][0]))

    print("\n" + "=" * 60)
    print(f"Polygon {polygon_id}")
    print(f"Text: {item['text']}")
    print(f"Character count: {len(item['text'])}")
    print(f"Box count: {len(inside)}")
    print(f"Difference: {len(inside) - len(item['text'])}")

    # Calculate IoU for every pair of boxes inside the polygon.
    all_pairs = []

    for i in range(len(inside)):
        for j in range(i + 1, len(inside)):

            a = inside[i]
            b = inside[j]

            iou = calculate_iou(a["box"], b["box"])

            all_pairs.append((iou, a["id"], b["id"]))

    all_pairs.sort(reverse=True)

    print("\nOverlapping box pairs (IoU >= 0.10):")

    suspicious = [
        pair for pair in all_pairs
        if pair[0] >= 0.10
    ]

    if not suspicious:
        print("No overlapping pairs found.")

    for iou, id_a, id_b in suspicious:
        print(f"Box {id_a} vs Box {id_b}: IoU = {iou:.3f}")

    print("\nTop 10 box pairs by IoU:")

    for iou, id_a, id_b in all_pairs[:10]:
        print(f"Box {id_a} vs Box {id_b}: IoU = {iou:.3f}")


# --------------------------------------------------
# 6. Print details of suspicious boxes
# --------------------------------------------------

print("\n" + "=" * 60)
print("Suspicious box details")

target_ids = [
    4, 139, 144, 145, 147,
    148, 149, 151, 153, 154, 156
]

prediction_by_id = {
    p["id"]: p
    for p in predictions
}

for target_id in target_ids:

    item = prediction_by_id.get(target_id)

    if item is None:
        print(f"Box {target_id}: not found")
        continue

    x1, y1, x2, y2 = item["box"]

    confidence = item["confidence"]

    confidence_text = (
        f"{confidence:.4f}"
        if confidence is not None
        else "not available"
    )

    print(
        f"Box {target_id}: "
        f"x1={x1:.1f}, y1={y1:.1f}, "
        f"x2={x2:.1f}, y2={y2:.1f}, "
        f"width={x2 - x1:.1f}, "
        f"height={y2 - y1:.1f}, "
        f"confidence={confidence_text}"
    )

print("\nInspection completed.")
