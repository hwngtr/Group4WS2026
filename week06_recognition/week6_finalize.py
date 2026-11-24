import argparse
import json
import math
from pathlib import Path

from PIL import Image
from nom_ocr_lab.recognition_runtime import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--page", required=True)
args = parser.parse_args()

config = load_config(
    Path("/data/projectg4/private_configs/recognition.yaml")
)

page_id = Path(args.page)

image_path = config.paths["images"] / page_id

label_path = (
    config.paths["detector_labels"]
    / page_id.with_suffix(".txt")
)

output = (
    config.paths["outputs"]
    / "detector_crops"
    / page_id.with_suffix("")
)

crop_dir = output / "crops"

scale = float(config.preprocessing["expand_ratio"])

with Image.open(image_path) as source:
    image = source.convert("RGB")

width, height = image.size

crop_dir.mkdir(parents=True, exist_ok=False)

records = []

for box_id, line in enumerate(
    label_path.read_text(encoding="utf-8").splitlines()
):
    fields = line.split()

    if not fields:
        continue

    assert len(fields) in (5, 6)

    class_id = int(fields[0])
    xc, yc, bw, bh = map(float, fields[1:5])

    confidence = (
        float(fields[5]) if len(fields) == 6 else None
    )

    cx = xc * width
    cy = yc * height

    box_width = bw * width
    box_height = bh * height

    assert box_width > 0 and box_height > 0

    pixel_box = [
        math.floor(cx - box_width / 2),
        math.floor(cy - box_height / 2),
        math.ceil(cx + box_width / 2),
        math.ceil(cy + box_height / 2),
    ]

    side = scale * max(box_width, box_height)

    # Expand around the original center.
    requested_box = [
        math.floor(cx - side / 2),
        math.floor(cy - side / 2),
        math.ceil(cx + side / 2),
        math.ceil(cy + side / 2),
    ]

    # Clip to page boundaries without shifting.
    expanded_box = [
        max(0, requested_box[0]),
        max(0, requested_box[1]),
        min(width, requested_box[2]),
        min(height, requested_box[3]),
    ]

    assert expanded_box[0] < expanded_box[2]
    assert expanded_box[1] < expanded_box[3]

    crop = image.crop(tuple(expanded_box))

    crop_path = crop_dir / f"box_{box_id:04d}.png"

    crop.save(crop_path)

    records.append({
        "page_id": page_id.as_posix(),
        "box_id": box_id,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "class_id": class_id,
        "confidence": confidence,
        "normalized_box": [xc, yc, bw, bh],
        "pixel_box": pixel_box,
        "expanded_box": expanded_box,
        "crop_path": str(crop_path),
        "crop_width": crop.width,
        "crop_height": crop.height,
        "scale": scale,
        "boundary_clipped": (
            requested_box != expanded_box
        ),
    })

manifest = output / "manifest.jsonl"

with manifest.open("w", encoding="utf-8") as f:
    for record in records:
        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

assert len(list(crop_dir.glob("*.png"))) == len(records)

print("===== WEEK 6 CROP EXPORT =====")
print("Page:", page_id)
print("Image size:", image.size)
print("Total crops:", len(records))
print("Scale:", scale)
print("Format: RGB PNG")
print("Boundary-clipped crops:", sum(
    r["boundary_clipped"] for r in records
))
print("Non-square crops:", sum(
    r["crop_width"] != r["crop_height"]
    for r in records
))
print("Character labels: NONE")
print("IDS labels: NONE")
print("Manifest:", manifest)
print("Output:", output)
print("WEEK 6 CROP EXPORT: PASSED")
