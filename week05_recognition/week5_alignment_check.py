from pathlib import Path
import csv

from PIL import Image
from shapely.geometry import Point, Polygon


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = Path(
    "/data/shared/project2026/nomnaocr/images/"
    "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.jpg"
)

LINE_LABEL_PATH = Path(
    "datasets/nomnaocr/line_labels/"
    "DVSKTT-1 Quyen thu/DVSKTT_thu_III_1a.txt"
)

PREDICTION_ROOT = Path(
    "runs/detect/runs/g4_week5_recognition/"
    "detector_predictions_unique"
)

MANIFEST_PATH = PREDICTION_ROOT / "prediction_manifest.tsv"

OUTPUT_CSV = Path("runs/week5_alignment_check.csv")

TARGET_POLYGONS = {6, 9}


# ============================================================
# READ LINE POLYGONS
# Format: x1,y1,x2,y2,x3,y3,x4,y4,text
# ============================================================

def read_line_labels(path):
    polygons = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            raw_line = raw_line.strip()

            if not raw_line:
                continue

            parts = raw_line.split(",", 8)

            if len(parts) != 9:
                print(
                    f"WARNING: Invalid label line {line_number}: "
                    f"{raw_line}"
                )
                continue

            try:
                coords = [float(value) for value in parts[:8]]
            except ValueError:
                print(
                    f"WARNING: Invalid coordinates at line "
                    f"{line_number}"
                )
                continue

            text = parts[8].strip()

            points = [
                (coords[i], coords[i + 1])
                for i in range(0, 8, 2)
            ]

            polygon = Polygon(points)

            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            if polygon.is_empty:
                print(
                    f"WARNING: Empty polygon at line {line_number}"
                )
                continue

            polygons.append({
                "polygon": polygon,
                "text": text,
                "source_line": line_number,
            })

    return polygons


# ============================================================
# FIND PREDICTION FILE THROUGH MANIFEST
# Manifest columns: label_file, image_path
# Prediction files are inside PREDICTION_ROOT/labels/
# ============================================================

def find_prediction_file(image_path):
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    target_path = str(image_path.resolve())

    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter="\t")

        required = {"label_file", "image_path"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Manifest must have columns: "
                "label_file and image_path"
            )

        matches = []

        for row in reader:
            source_image = row["image_path"].strip()

            if str(Path(source_image).resolve()) == target_path:
                matches.append(row)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one manifest entry for:\n"
            f"{target_path}\n"
            f"Found: {len(matches)}"
        )

    label_name = Path(matches[0]["label_file"].strip())

    # Manifest currently stores the filename only.
    candidates = []

    if label_name.is_absolute():
        candidates.append(label_name)
    else:
        candidates.extend([
            PREDICTION_ROOT / "labels" / label_name,
            PREDICTION_ROOT / label_name,
        ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Prediction file was listed in the manifest but not found.\n"
        "Tried:\n"
        + "\n".join(str(path) for path in candidates)
    )


# ============================================================
# READ YOLO PREDICTIONS
# Format: class xc yc width height confidence
# Coordinates are normalized to image dimensions.
# ============================================================

def read_predictions(path, image_width, image_height):
    predictions = []

    with path.open("r", encoding="utf-8-sig") as file:
        for box_id, raw_line in enumerate(file, start=1):
            parts = raw_line.strip().split()

            if not parts:
                continue

            if len(parts) < 5:
                print(
                    f"WARNING: Invalid prediction line {box_id}: "
                    f"{raw_line.strip()}"
                )
                continue

            try:
                class_id = int(float(parts[0]))
                xc, yc, width, height = map(float, parts[1:5])

                confidence = (
                    float(parts[5]) if len(parts) >= 6 else None
                )

            except ValueError:
                print(
                    f"WARNING: Cannot parse prediction line "
                    f"{box_id}"
                )
                continue

            center_x = xc * image_width
            center_y = yc * image_height
            box_width = width * image_width
            box_height = height * image_height

            predictions.append({
                "box_id": box_id,
                "class_id": class_id,
                "center_x": center_x,
                "center_y": center_y,
                "x1": center_x - box_width / 2,
                "y1": center_y - box_height / 2,
                "x2": center_x + box_width / 2,
                "y2": center_y + box_height / 2,
                "width": box_width,
                "height": box_height,
                "confidence": confidence,
            })

    return predictions


# ============================================================
# SELECT PREDICTED BOXES WHOSE CENTERS ARE IN THE POLYGON
# ============================================================

def select_boxes_for_polygon(predictions, polygon):
    selected = []

    for box in predictions:
        center = Point(
            box["center_x"],
            box["center_y"]
        )

        if polygon.covers(center):
            selected.append(box)

    # Vertical text: top-to-bottom order.
    selected.sort(
        key=lambda box: (
            box["center_y"],
            box["center_x"]
        )
    )

    return selected


# ============================================================
# MAIN
# ============================================================

def main():
    print("Starting Week 5 alignment check...", flush=True)

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    if not LINE_LABEL_PATH.is_file():
        raise FileNotFoundError(
            f"Line labels not found: {LINE_LABEL_PATH}"
        )

    with Image.open(IMAGE_PATH) as image:
        image_width, image_height = image.size

    print(f"Image: {IMAGE_PATH}")
    print(f"Image size: {image_width} x {image_height}")

    line_labels = read_line_labels(LINE_LABEL_PATH)
    print(f"Number of line polygons: {len(line_labels)}")

    prediction_path = find_prediction_file(IMAGE_PATH)
    print(f"Prediction file: {prediction_path}")

    predictions = read_predictions(
        prediction_path,
        image_width,
        image_height
    )

    print(f"Total predictions: {len(predictions)}")

    output_rows = []

    for polygon_index, item in enumerate(line_labels, start=1):
        if polygon_index not in TARGET_POLYGONS:
            continue

        text = item["text"]
        polygon = item["polygon"]

        selected = select_boxes_for_polygon(
            predictions,
            polygon
        )

        character_count = len(text)
        box_count = len(selected)
        difference = box_count - character_count

        print("\n" + "=" * 75)
        print(f"POLYGON {polygon_index}")
        print(f"Text: {text}")
        print(f"Characters: {character_count}")
        print(f"Predicted boxes: {box_count}")
        print(f"Difference (boxes - characters): {difference}")

        if difference == 0:
            print(
                "Count status: EQUAL — individual alignment "
                "still needs visual verification."
            )
        else:
            print(
                "Count status: MISMATCH — do not generate "
                "training crops yet."
            )

        print("-" * 75)
        print(
            f"{'Box ID':>6} {'Center X':>10} {'Center Y':>10} "
            f"{'Width':>9} {'Height':>9} {'Confidence':>11}"
        )

        for box in selected:
            confidence = box["confidence"]

            confidence_text = (
                f"{confidence:.4f}"
                if confidence is not None
                else "N/A"
            )

            print(
                f"{box['box_id']:>6} "
                f"{box['center_x']:>10.2f} "
                f"{box['center_y']:>10.2f} "
                f"{box['width']:>9.2f} "
                f"{box['height']:>9.2f} "
                f"{confidence_text:>11}"
            )

            output_rows.append({
                "image_path": str(IMAGE_PATH),
                "polygon_index": polygon_index,
                "ground_truth_text": text,
                "character_count": character_count,
                "box_count": box_count,
                "count_difference": difference,
                "box_id": box["box_id"],
                "class_id": box["class_id"],
                "center_x": round(box["center_x"], 3),
                "center_y": round(box["center_y"], 3),
                "x1": round(box["x1"], 3),
                "y1": round(box["y1"], 3),
                "x2": round(box["x2"], 3),
                "y2": round(box["y2"], 3),
                "width": round(box["width"], 3),
                "height": round(box["height"], 3),
                "confidence": confidence,
                "alignment_status": "NOT_YET_ALIGNED",
            })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_path",
        "polygon_index",
        "ground_truth_text",
        "character_count",
        "box_count",
        "count_difference",
        "box_id",
        "class_id",
        "center_x",
        "center_y",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "confidence",
        "alignment_status",
    ]

    with OUTPUT_CSV.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 75)
    print(f"CSV saved: {OUTPUT_CSV}")
    print(f"CSV rows: {len(output_rows)}")
    print("Alignment status: NOT_YET_ALIGNED")
    print(
        "This script checks box counts and positions only. "
        "It does not assign character labels or generate crops."
    )


if __name__ == "__main__":
    main()
