import argparse
import json
from pathlib import Path
from dataclasses import replace

import torch
from PIL import Image

from nom_ocr_lab.recognition import load_vocabulary
from nom_ocr_lab.recognition_runtime import (
    load_config,
    RecognitionCrop,
    RecognizerRuntime,
    preprocess,
)

parser = argparse.ArgumentParser()
parser.add_argument("--page", required=True)
parser.add_argument("--batch-size", type=int, default=4)
args = parser.parse_args()

assert args.batch_size > 0

torch.set_num_threads(2)

# 1. Load configuration.
config = load_config(
    Path("/data/projectg4/private_configs/recognition.yaml")
)

config = replace(
    config,
    inference={**config.inference, "device": "cpu"},
)

# 2. Load vocabulary in original order.
vocabulary = load_vocabulary(config.paths["vocabulary"])

tokens = ["<pad>", "<sos>", "<eos>"] + vocabulary

assert len(tokens) == config.model["vocab_size"]

page_id = Path(args.page)

root = (
    config.paths["outputs"]
    / "detector_crops"
    / page_id.with_suffix("")
)

manifest = root / "manifest.jsonl"

records = [
    json.loads(line)
    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert records
assert all(r["page_id"] == args.page for r in records)
assert len({r["box_id"] for r in records}) == len(records)

label_path = (
    config.paths["detector_labels"]
    / page_id.with_suffix(".txt")
)

expected_ids = [
    i for i, line in enumerate(
        label_path.read_text().splitlines()
    )
    if line.strip()
]

assert [r["box_id"] for r in records] == expected_ids

print("===== INPUT =====")
print("Page:", args.page)
print("Total crops:", len(records))
print("Vocabulary size:", len(tokens))
print("Batch size:", args.batch_size)
print("Prefix: <sos>")
print("Device: CPU")

# 3. Load recognizer.
print("\n===== LOADING RECOGNIZER =====")

runtime = RecognizerRuntime(config)

print("Checkpoint loaded successfully")

report = []

# 4. Process crops in small batches.
for start in range(0, len(records), args.batch_size):

    batch = records[start:start + args.batch_size]
    tensors = []

    for record in batch:

        with Image.open(record["crop_path"]) as source:
            image = source.convert("RGB")

        crop = RecognitionCrop(
            page_id=record["page_id"],
            box_id=record["box_id"],
            image_path=Path(record["image_path"]),
            class_id=record["class_id"],
            confidence=record["confidence"],
            normalized_box=tuple(record["normalized_box"]),
            pixel_box=tuple(record["pixel_box"]),
            expanded_box=tuple(record["expanded_box"]),
            image=image,
        )

        tensors.append(preprocess(crop, config))

    images = torch.stack(tensors)

    # One SOS prefix for every crop.
    prefixes = torch.full(
        (len(batch), 1),
        config.sos_idx,
        dtype=torch.long,
    )

    # 5. Forward pass.
    logits = runtime.teacher_forced_logits(
        images,
        prefixes,
    )

    assert logits.shape == (
        len(batch), 1, len(tokens)
    )

    assert torch.isfinite(logits).all()

    # 6. Softmax over vocabulary.
    rows = logits[:, -1, :]
    probabilities = torch.softmax(rows, dim=-1)

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(len(batch)),
        atol=1e-5,
    )

    values, indices = rows.topk(5, dim=-1)

    # 7. Collect per-box Top-5 tokens.
    for i, record in enumerate(batch):

        candidates = []

        for rank in range(5):

            token_id = int(indices[i, rank])

            candidates.append({
                "rank": rank + 1,
                "token_id": token_id,
                "token": tokens[token_id],
                "logit": values[i, rank].item(),
                "probability": probabilities[
                    i, token_id
                ].item(),
            })

        report.append({
            "page_id": record["page_id"],
            "box_id": record["box_id"],
            "image_path": record["image_path"],
            "crop_path": record["crop_path"],
            "detector_confidence": record["confidence"],
            "direction": "L2R",
            "prefix": ["<sos>"],
            "prefix_ids": [config.sos_idx],
            "vocabulary_size": len(tokens),
            "top_tokens": candidates,
        })

    print(
        f"Processed {len(report)}/{len(records)} crops"
    )

# 8. Validate and save JSONL report.
assert len(report) == len(records)

assert all(
    len(r["top_tokens"]) == 5
    for r in report
)

assert [r["box_id"] for r in report] == expected_ids

output = root / "top_tokens.jsonl"

with output.open("w", encoding="utf-8") as f:
    for row in report:
        f.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )

# 9. Display first five results.
print("\n===== FIRST 5 BOXES =====")

for row in report[:5]:

    print(
        f"\nBox ID: {row['box_id']} | "
        f"Detector confidence: "
        f"{row['detector_confidence']}"
    )

    for item in row["top_tokens"]:
        print(
            f"Top {item['rank']} | "
            f"ID={item['token_id']} | "
            f"Token={item['token']} | "
            f"Logit={item['logit']:.6f} | "
            f"P={item['probability']:.6f}"
        )

print("\n===== PAGE INSPECTION SUMMARY =====")
print("Total detector boxes:", len(expected_ids))
print("Processed crops:", len(report))
print("Report records:", len(report))
print("Candidates per crop: 5")
print("Total candidates:", len(report) * 5)
print("Missing boxes: 0")
print("Box IDs preserved: YES")
print("Greedy decoding: NOT USED")
print("Report:", output)
print("WEEK 6 PAGE INSPECTION: PASSED")
