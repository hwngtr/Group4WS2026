from pathlib import Path
import hashlib

from ultralytics import YOLO

ROOT = Path("/data/projectg4/nom-ocr-project")

MODEL_PATH = (
    ROOT
    / "runs/detect/runs/g4_nakagawa_from_nomnaocr/best-1280/weights/best.pt"
)

IMAGE_LIST = ROOT / "nomnaocr_images.txt"

OUTPUT_DIR = (
    ROOT
    / "runs/detect/runs/g4_week5_recognition/detector_predictions_unique"
)

OUTPUT_LABELS = OUTPUT_DIR / "labels"
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

images = [
    line.strip()
    for line in IMAGE_LIST.read_text().splitlines()
    if line.strip()
]

model = YOLO(str(MODEL_PATH))

processed = 0
failed = []

for index, image_path in enumerate(images, start=1):
    image = Path(image_path)

    if not image.is_file():
        failed.append((image_path, "Image not found"))
        continue

    # Hash the full image path so same-named images remain distinct.
    path_hash = hashlib.sha1(
        str(image.resolve()).encode("utf-8")
    ).hexdigest()[:10]

    output_name = f"{image.stem}__{path_hash}.txt"
    output_file = OUTPUT_LABELS / output_name

    try:
        results = model.predict(
            source=str(image),
            imgsz=1280,
            conf=0.05,
            iou=0.7,
            max_det=500,
            device=0,
            save=False,
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes

        with output_file.open("w", encoding="utf-8") as f:
            if boxes is not None and len(boxes) > 0:
                xywhn = boxes.xywhn.cpu().tolist()
                classes = boxes.cls.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()

                for cls, coords, conf in zip(
                    classes, xywhn, confidences
                ):
                    xc, yc, width, height = coords
                    f.write(
                        f"{int(cls)} "
                        f"{xc:.6f} {yc:.6f} "
                        f"{width
:.6f} {height:.6f} "
                        f"{conf:.6f}\n"
                    )

        processed += 1

    except Exception as exc:
        failed.append((image_path, str(exc)))

    if index % 100 == 0 or index == len(images):
        print(
            f"Progress: {index}/{len(images)} | "
            f"successful: {processed} | failed: {len(failed)}"
        )

# Save a manifest linking each generated label to its original image.
manifest_path = OUTPUT_DIR / "prediction_manifest.tsv"

with manifest_path.open("w", encoding="utf-8") as f:
    f.write("label_file\timage_path\n")

    for image_path in images:
        image = Path(image_path)
        path_hash = hashlib.sha1(
            str(image.resolve()).encode("utf-8")
        ).hexdigest()[:10]

        label_name = f"{image.stem}__{path_hash}.txt"
        label_file = OUTPUT_LABELS / label_name

        if label_file.exists():
            f.write(f"{label_name}\t{image_path}\n")

failure_path = OUTPUT_DIR / "failed_images.tsv"

with failure_path.open("w", encoding="utf-8") as f:
    f.write("image_path\terror\n")

    for image_path, error in failed:
        f.write(f"{image_path}\t{error}\n")

print("\nFinished")
print("Images in list:", len(images))
print("Successfully processed:", processed)
print("Failed:", len(failed))
print("Prediction labels:", len(list(OUTPUT_LABELS.glob("*.txt"))))
print("Manifest:", manifest_path)
print("Failures:", failure_path)
