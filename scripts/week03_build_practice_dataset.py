from __future__ import annotations

"""Build the Week 3 practice detection dataset from a staged source sample."""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from nom_ocr_alt.detection import convert_label_lines, pixel_box_to_yolo


def main() -> int:
    """Build the practice dataset and write its assignment record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sample", type=Path, required=True)
    parser.add_argument("--dataset-out", type=Path, required=True)
    parser.add_argument("--assignment-out", type=Path, required=True)
    args = parser.parse_args()

    from PIL import Image

    source_sample = args.source_sample
    dataset_out = args.dataset_out
    manifest_path = source_sample / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    if len(entries) != 24:
        raise SystemExit(f"expected 24 entries in {manifest_path}, got {len(entries)}")
    images = [entry["image"] for entry in entries]
    if len(set(images)) != len(images):
        raise SystemExit(f"image values in {manifest_path} are not unique")

    shuffled = list(entries)
    random.Random(2026).shuffle(shuffled)
    assigned: list[tuple[dict, str]] = []
    for index, entry in enumerate(shuffled):
        if index < 18:
            split = "train"
        elif index < 20:
            split = "val"
        else:
            split = "test"
        assigned.append((entry, split))

    assignment_entries: list[dict] = []
    for entry, split in assigned:
        image_rel = Path(entry["image"])
        raw_label_rel = Path(entry["raw_label"])
        if raw_label_rel.suffix != ".txt":
            raw_label_rel = raw_label_rel.with_suffix(".txt")
        source_image = source_sample / "images" / image_rel
        source_label = source_sample / "labels" / Path(entry["raw_label"])
        destination_image = dataset_out / "images" / split / image_rel
        destination_label = dataset_out / "labels" / split / raw_label_rel

        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, destination_image)

        with Image.open(source_image) as image:
            width, height = image.size
        lines = source_label.read_text(encoding="utf-8").splitlines()
        rows = convert_label_lines(lines, width, height)
        destination_label.write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )
        assignment_entries.append(
            {
                "image": entry["image"],
                "raw_label": entry["raw_label"],
                "split": split,
                "boxes": len(rows),
            }
        )

    first_entry = entries[0]
    first_source_image = source_sample / "images" / Path(first_entry["image"])
    first_source_label = source_sample / "labels" / Path(first_entry["raw_label"])
    with Image.open(first_source_image) as image:
        first_width, first_height = image.size
    first_lines = first_source_label.read_text(encoding="utf-8").splitlines()
    first_raw_row = next(line.strip() for line in first_lines if line.strip())
    first_fields = first_raw_row.split()
    first_x1, first_y1, first_x2, first_y2 = (float(value) for value in first_fields[1:5])
    first_converted = pixel_box_to_yolo(
        first_x1, first_y1, first_x2, first_y2, first_width, first_height
    )
    manual_first_box = {
        "image": first_entry["image"],
        "raw_row": first_raw_row,
        "width": first_width,
        "height": first_height,
        "converted": [0] + [round(value, 6) for value in first_converted],
    }

    dataset_out.mkdir(parents=True, exist_ok=True)
    data_yaml = "\n".join(
        [
            f"path: {dataset_out.resolve()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "nc: 1",
            "names:",
            "  0: character",
        ]
    ) + "\n"
    (dataset_out / "data.yaml").write_text(data_yaml, encoding="utf-8")

    assignment = {
        "source_manifest": str(manifest_path.resolve()),
        "seed": 2026,
        "counts": {"train": 18, "val": 2, "test": 4},
        "entries": sorted(assignment_entries, key=lambda item: item["image"]),
        "manual_first_box": manual_first_box,
    }
    args.assignment_out.parent.mkdir(parents=True, exist_ok=True)
    args.assignment_out.write_text(
        json.dumps(assignment, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"train=18 val=2 test=4 dataset_out={dataset_out.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
