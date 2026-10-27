from pathlib import Path
import csv

INPUT_CSV = Path("runs/week5_alignment_check.csv")
OUTPUT_CSV = Path("runs/week5_nms_experiment.csv")

TARGET_POLYGONS = {
    6: 18,
    9: 19,
}

IOU_THRESHOLDS = [0.3, 0.5, 0.7]


def calculate_iou(a, b):
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])

    intersection = (
        max(0.0, right - left)
        * max(0.0, bottom - top)
    )

    area_a = (
        max(0.0, a["x2"] - a["x1"])
        * max(0.0, a["y2"] - a["y1"])
    )

    area_b = (
        max(0.0, b["x2"] - b["x1"])
        * max(0.0, b["y2"] - b["y1"])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def run_nms(boxes, threshold):
    # Xét box confidence cao trước.
    candidates = sorted(
        boxes,
        key=lambda box: box["confidence"],
        reverse=True,
    )

    kept = []

    while candidates:
        current = candidates.pop(0)
        kept.append(current)

        remaining = []

        for candidate in candidates:
            iou = calculate_iou(current, candidate)

            if iou <= threshold:
                remaining.append(candidate)

        candidates = remaining

    return kept


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find input file: {INPUT_CSV}"
        )

    with INPUT_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Input CSV is empty.")

    required_columns = {
        "polygon_index",
        "box_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
    }

    missing = required_columns - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    results = []

    for polygon_index, character_count in TARGET_POLYGONS.items():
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

        print(f"\n{'=' * 55}")
        print(f"Polygon {polygon_index}")
        print(f"Ground-truth characters: {character_count}")
        print(f"Original boxes: {len(boxes)}")

        for threshold in IOU_THRESHOLDS:
            kept = run_nms(boxes, threshold)
            kept_ids = [box["box_id"] for box in kept]
            kept_ids.sort()

            print(f"\nIoU threshold: {threshold}")
            print(f"Remaining boxes: {len(kept)}")
            print(f"Kept IDs: {kept_ids}")
            print(
                f"Difference from character count: "
                f"{len(kept) - character_count:+d}"
            )

            kept_set = set(kept_ids)
            removed_ids = sorted(
                box["box_id"]
                for box in boxes
                if box["box_id"] not in kept_set
            )

            print(f"Removed IDs: {removed_ids}")

            results.append({
                "polygon_index": polygon_index,
                "character_count": character_count,
                "iou_threshold": threshold,
                "original_boxes": len(boxes),
                "remaining_boxes": len(kept),
                "difference": len(kept) - character_count,
                "kept_ids": ";".join(map(str, kept_ids)),
                "removed_ids": ";".join(map(str, removed_ids)),
            })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "polygon_index",
                "character_count",
                "iou_threshold",
                "original_boxes",
                "remaining_boxes",
                "difference",
                "kept_ids",
                "removed_ids",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'=' * 55}")
    print(f"Results saved to: {OUTPUT_CSV}")
    print("Original predictions were not modified.")


if __name__ == "__main__":
    main()
