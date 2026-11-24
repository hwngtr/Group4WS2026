"""Week 7: full detection-to-recognition pipeline."""

import argparse
import csv
import hashlib
import json
import math
import time
import fcntl
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageChops

from week7_inference import (
    decode_batch,
    load_config,
    RecognizerRuntime,
    CONFIG,
)

from week7_ids_lookup import (
    load_vocabulary,
    load_expanded_ids,
    build_reverse_mapping,
    lookup_sequences,
    VOCAB_PATH,
    IDS_PATH,
)

ROOT = Path("/data/projectg4/nom-ocr-project")

IMAGES = Path("/data/shared/project2026/nomnaocr/images")

LABELS = Path(
    "/data/projectg4/predictions/week04-nomnaocr/labels"
)

MANIFEST = (
    ROOT / "runs/detect/runs/g4_week5_recognition"
    / "detector_predictions_unique/prediction_manifest.tsv"
)

OUTPUT = ROOT / "runs/week7_recognition/full_v1"

SAMPLE = "Luc Van Tien/nlvnpf-0059-002.jpg"

SAMPLE_MANIFEST = (
    ROOT / "runs/week6_recognition/detector_crops"
    / Path(SAMPLE).with_suffix("") / "manifest.jsonl"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def relative_image(value):
    path = Path(value)

    candidates = (
        [path] if path.is_absolute()
        else [IMAGES / path, IMAGES.parent / path, ROOT / path]
    )

    for candidate in candidates:
        if candidate.is_file():
            try:
                return candidate.resolve().relative_to(
                    IMAGES.resolve()
                )
            except ValueError:
                continue

    raise ValueError(f"Cannot resolve image: {value}")


def read_boxes(path):
    boxes = []

    for box_id, line in enumerate(
        path.read_text(encoding="utf-8").splitlines()
    ):
        if not line.strip():
            continue

        fields = line.split()

        if len(fields) != 6:
            raise ValueError(f"Invalid detection row: {path}")

        cls, x, y, w, h, confidence = map(float, fields)

        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid box: {path}, {box_id}")

        boxes.append({
            "box_id": box_id,
            "class_id": int(cls),
            "normalized_box": [x, y, w, h],
            "confidence": confidence,
        })

    return boxes


def load_pages():
    pages = []
    seen = set()

    with MANIFEST.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            rel = relative_image(row["image_path"])

            if rel in seen:
                raise ValueError(f"Duplicate page: {rel}")

            seen.add(rel)

            image = IMAGES / rel
            label = LABELS / rel.with_suffix(".txt")

            if not label.is_file():
                raise FileNotFoundError(label)

            pages.append({
                "relative": rel,
                "image": image,
                "label": label,
                "count": len(read_boxes(label)),
                "label_sha256": sha256(label),
            })

    total = sum(p["count"] for p in pages)

    assert len(pages) == 2953, len(pages)
    assert total == 472338, total

    print("Pages:", len(pages))
    print("Detector boxes:", total)
    print("Empty pages:", sum(p["count"] == 0 for p in pages))

    return pages


def crop_box(image, box):
    width, height = image.size

    x, y, w, h = box["normalized_box"]

    cx, cy = x * width, y * height
    bw, bh = w * width, h * height

    pixel_box = [
        math.floor(cx - bw / 2),
        math.floor(cy - bh / 2),
        math.ceil(cx + bw / 2),
        math.ceil(cy + bh / 2),
    ]

    half = 1.2 * max(bw, bh) / 2

    nominal = [
        math.floor(cx - half),
        math.floor(cy - half),
        math.ceil(cx + half),
        math.ceil(cy + half),
    ]

    expanded = [
        max(0, nominal[0]),
        max(0, nominal[1]),
        min(width, nominal[2]),
        min(height, nominal[3]),
    ]

    if expanded[2] <= expanded[0] or expanded[3] <= expanded[1]:
        raise ValueError(f"Invalid expanded box: {expanded}")

    crop = image.crop(tuple(expanded))

    metadata = {
        **box,
        "pixel_box": pixel_box,
        "expanded_box": expanded,
        "crop_width": crop.width,
        "crop_height": crop.height,
        "scale": 1.2,
        "boundary_clipped": nominal != expanded,
    }

    return crop, metadata


def preprocess(crop):
    crop = crop.convert("RGB")
    crop = crop.resize(
        (128, 128),
        Image.Resampling.BILINEAR,
    )
    crop = ImageOps.invert(crop)

    array = np.array(crop, dtype=np.float32) / 255.0

    return torch.from_numpy(array).permute(2, 0, 1)


def check_crop_contract(pages):
    """Compare RAM crops with the exported Week 6 crops."""

    sample = next(
        p for p in pages
        if p["relative"].as_posix() == SAMPLE
    )

    old = [
        json.loads(line)
        for line in SAMPLE_MANIFEST.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    boxes = read_boxes(sample["label"])

    assert len(old) == len(boxes) == 107

    with Image.open(sample["image"]) as source:
        image = source.convert("RGB")

    for box, reference in zip(boxes, old):

        crop, metadata = crop_box(image, box)

        for key in (
            "box_id",
            "normalized_box",
            "pixel_box",
            "expanded_box",
            "confidence",
        ):
            assert metadata[key] == reference[key], (
                "Crop contract mismatch",
                box["box_id"],
                key,
                metadata[key],
                reference[key],
            )

        path = Path(reference["crop_path"])

        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as saved:
            saved = saved.convert("RGB")

            assert crop.size == saved.size

            assert ImageChops.difference(
                crop, saved
            ).getbbox() is None, (
                "Crop pixels differ", box["box_id"]
            )

    print("WEEK 6 CROP CONTRACT: 107/107 PASSED")

    page_id = old[0]["page_id"]

    if page_id == SAMPLE:
        return True

    if page_id == Path(SAMPLE).with_suffix("").as_posix():
        return False

    raise ValueError(f"Unexpected page_id format: {page_id}")


def process_page(
    page, model, device, vocabulary, reverse,
    batch_size, max_length, keep_suffix,
):
    rel = page["relative"]

    page_id = (
        rel.as_posix() if keep_suffix
        else rel.with_suffix("").as_posix()
    )

    boxes = read_boxes(page["label"])

    metadata = []
    predictions = []

    if boxes:
        with Image.open(page["image"]) as source:
            image = source.convert("RGB")

        for start in range(0, len(boxes), batch_size):

            tensors = []

            for box in boxes[start:start + batch_size]:

                crop, record = crop_box(image, box)

                metadata.append({
                    **record,
                    "page_id": page_id,
                    "image_path": str(page["image"]),
                    "label_path": str(page["label"]),
                })

                tensors.append(preprocess(crop))

            images = torch.stack(tensors).to(device)

            results = decode_batch(
                model, images, max_length
            )

            predictions.extend(results)

    sequences = [r["tokens"] for r in predictions]

    resolved, unique_count = lookup_sequences(
        sequences, vocabulary, reverse
    )

    records = []

    for source, prediction, lookup in zip(
        metadata, predictions, resolved
    ):
        records.append({
            **source,
            "winning_direction": prediction["best"],
            "agreement": prediction["agreement"],
            "l2r": asdict(prediction["l2r"]),
            "r2l": asdict(prediction["r2l"]),
            "chosen_tokens": lookup["tokens"],
            "chosen_ids": lookup["ids"],
            "unicode_candidates": lookup["unicode_candidates"],
        })

    assert len(records) == len(boxes) == page["count"]

    summary = {
        "page_id": page_id,
        "input_boxes": len(boxes),
        "output_records": len(records),
        "unique_sequences": unique_count,
        "single_candidate": sum(
            len(r["unicode_candidates"]) == 1 for r in records
        ),
        "ambiguous": sum(
            len(r["unicode_candidates"]) > 1 for r in records
        ),
        "unmatched": sum(
            not r["unicode_candidates"] for r in records
        ),
        "direction_agreement": sum(
            r["agreement"] for r in records
        ),
        "l2r_wins": sum(
            not r["agreement"] and
            r["winning_direction"] == "l2r"
            for r in records
        ),
        "r2l_wins": sum(
            not r["agreement"] and
            r["winning_direction"] == "r2l"
            for r in records
        ),
        "l2r_not_stopped": sum(
            not r["l2r"]["stopped"] for r in records
        ),
        "r2l_not_stopped": sum(
            not r["r2l"]["stopped"] for r in records
        ),
        "label_sha256": page["label_sha256"],
    }

    assert (
        summary["single_candidate"]
        + summary["ambiguous"]
        + summary["unmatched"]
        == len(records)
    )

    assert (
        summary["direction_agreement"]
        + summary["l2r_wins"]
        + summary["r2l_wins"]
        == len(records)
    )

    return records, summary


def output_paths(page):
    base = OUTPUT / "pages" / page["relative"]

    return (
        Path(str(base) + ".jsonl"),
        Path(str(base) + ".done.json"),
    )


def completed(page):
    prediction_path, done_path = output_paths(page)

    if not prediction_path.is_file() or not done_path.is_file():
        return None

    summary = json.loads(
        done_path.read_text(encoding="utf-8")
    )

    if (
        summary["output_records"] != page["count"]
        or summary["label_sha256"] != page["label_sha256"]
        or summary["output_sha256"] != sha256(prediction_path)
    ):
        return None

    return summary


def check_run_metadata(args):
    files = [
        CONFIG,
        VOCAB_PATH,
        IDS_PATH,
        MANIFEST,
        Path("/data/projectg4/models/recognizer/litbttr.ckpt"),
    ]

    files += sorted(
        (ROOT / "week07_recognition").glob("week7_*.py")
    )

    metadata = {
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "files": {
            str(path): sha256(path)
            for path in files
        },
    }

    path = OUTPUT / "run_metadata.json"

    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))

        if previous != metadata:
            raise RuntimeError(
                "Configuration or source changed. "
                "Do not mix outputs from different runs."
            )
    else:
        atomic_write(
            path, json.dumps(metadata, indent=2)
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=63)
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args()

    assert args.batch_size > 0
    assert args.max_length > 0

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pages = load_pages()
    keep_suffix = check_crop_contract(pages)

    if args.check_only:
        print("PIPELINE PREFLIGHT: PASSED")
        return

    # Prevent two jobs from writing the same output.
    with (OUTPUT / "pipeline.lock").open("w") as lock:

        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        check_run_metadata(args)

        assert torch.cuda.is_available()

        device = torch.device("cuda:0")

        config = load_config(CONFIG, require_files=True)
        runtime = RecognizerRuntime(config)

        model = runtime.backend.model.to(device).eval()

        vocabulary = load_vocabulary(VOCAB_PATH)

        reverse = build_reverse_mapping(
            load_expanded_ids(IDS_PATH)
        )

        print("Device:", next(model.parameters()).device)

        summaries = []
        processed_boxes = 0
        new_boxes = 0
        start_time = time.monotonic()

        for i, page in enumerate(pages, 1):

            summary = completed(page)

            if summary is None:

                records, summary = process_page(
                    page, model, device,
                    vocabulary, reverse,
                    args.batch_size, args.max_length,
                    keep_suffix,
                )

                prediction_path, done_path = output_paths(page)

                atomic_write(
                    prediction_path,
                    "".join(
                        json.dumps(
                            r, ensure_ascii=False, allow_nan=False
                        ) + "\n"
                        for r in records
                    ),
                )

                summary["output_sha256"] = sha256(
                    prediction_path
                )

                # Write the completion marker only after output.
                atomic_write(
                    done_path,
                    json.dumps(summary, ensure_ascii=False, indent=2),
                )

                new_boxes += len(records)

            summaries.append(summary)
            processed_boxes += summary["output_records"]

            if i % 10 == 0 or i == len(pages):

                elapsed = max(time.monotonic() - start_time, 1)

                print(
                    f"Pages: {i}/{len(pages)} | "
                    f"Boxes: {processed_boxes}/472338 | "
                    f"New speed: {new_boxes/elapsed:.2f} boxes/s",
                    flush=True,
                )

        assert len(summaries) == 2953
        assert processed_boxes == 472338

        total = {
            "pages": len(summaries),
            "empty_pages": sum(
                s["input_boxes"] == 0 for s in summaries
            ),
        }

        keys = [
            "input_boxes",
            "output_records",
            "single_candidate",
            "ambiguous",
            "unmatched",
            "direction_agreement",
            "l2r_wins",
            "r2l_wins",
            "l2r_not_stopped",
            "r2l_not_stopped",
        ]

        for key in keys:
            total[key] = sum(s[key] for s in summaries)

        atomic_write(
            OUTPUT / "page_manifest.jsonl",
            "".join(
                json.dumps(s, ensure_ascii=False) + "\n"
                for s in summaries
            ),
        )

        atomic_write(
            OUTPUT / "summary.json",
            json.dumps(total, ensure_ascii=False, indent=2),
        )

        print("\n===== FULL PIPELINE SUMMARY =====")
        print(json.dumps(total, indent=2))
        print("FULL PIPELINE: PASSED")


if __name__ == "__main__":
    main()
