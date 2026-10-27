from pathlib import Path
import csv
from itertools import combinations

INPUT_CSV = Path("runs/week5_alignment_check.csv")
OUTPUT_CSV = Path("runs/week5_iou_check.csv")
TARGET_POLYGONS = {6, 9}
IOU_THRESHOLD = 0.1


def calculate_iou(a, b):
    x_left = max(a["x1"], b["x1"])
    y_top = max(a["y1"], b["y1"])
    x_right = min(a["x2"], b["x2"])
    y_bottom = min(a["y2"], b["y2"])

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)
    intersection = intersection_width * intersection_height

    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Cannot find input CSV: {INPUT_CSV}")

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("Input CSV contains no rows.")

    required = {
        "polygon_index", "box_id", "x1", "y1", "x2", "y2", "confidence"
    }
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing)}. "
            f"Available columns: {list(rows[0].keys())}"
        )

    results = []

    for polygon_index in sorted(TARGET_POLYGONS):
        boxes = []

        for row in rows:
            if int(row["polygon_index"]) != polygon_index:
                continue

            boxes.append({
                "polygon_index": polygon_index,
                "box_id": int(row["box_id"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "confidence": float(row["confidence"]),
            })

        print(f"\nPolygon {polygon_index}: {len(boxes)} boxes")

        for a, b in combinations(boxes, 2):
            iou = calculate_iou(a, b)
            if iou >= IOU_THRESHOLD:
                result = {
                    "polygon_index": polygon_index,
                    "box_id_1": a["box_id"],
                    "confidence_1": a["confidence"],
                    "box_id_2": b["box_id"],
                    "confidence_2": b["confidence"],
                    "iou": iou,
                }
                results.append(result)
                print(
                    f"Box {a['box_id']} vs {b['box_id']} | "
                    f"IoU={iou:.3f} | "
                    f"conf={a['confidence']:.3f}, {b['confidence']:.3f}"
                )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "polygon_index", "box_id_1", "confidence_1",
        "box_id_2", "confidence_2", "iou"
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nTotal overlapping pairs (IoU >= {IOU_THRESHOLD}): {len(results)}")
    print(f"Saved results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
