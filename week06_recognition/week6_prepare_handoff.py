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

torch.set_num_threads(2)

config = load_config(
    Path("/data/projectg4/private_configs/recognition.yaml"),
    require_files=False,
)

config = replace(
    config,
    inference={**config.inference, "device": "cpu"},
)

tokens = ["<pad>", "<sos>", "<eos>"] + load_vocabulary(
    config.paths["vocabulary"]
)

token_to_id = {
    token: i for i, token in enumerate(tokens)
}

assert len(tokens) == config.model["vocab_size"]

root = Path("/data/shared/project2026/tkh-mth2k2-crops")

samples = [
    (
        "Chinese",
        "林",
        "⿰木木",
        root / "MTH1200/images/GL_1047_3_15_0002_林.png",
    )
]

# Find a known Nom character from Week 5.
nom_examples = {
    "𡛔": "⿰女丐",
    "𦖑": "⿰耳⿱宀且",
    "𡦂": "⿰⿱宀子⿱宀子",
    "𣎃": "⿰月⿱⺌⿵冂口",
    "𠽮": "⿰口⿰扌⿱日⿱一龰",
}

for path in (root / "TKH/images").glob("*.png"):
    character = path.stem.rsplit("_", 1)[-1]

    if character in nom_examples:
        samples.append(
            (
                "Nom",
                character,
                nom_examples[character],
                path,
            )
        )
        break

if len(samples) == 1:
    print("No matching Nom sample found.")
    print("Chinese inspection will continue.")

print("===== LOADING RECOGNIZER =====")
runtime = RecognizerRuntime(config)
print("Checkpoint loaded successfully")

report = []

for category, character, ids, path in samples:

    with Image.open(path) as source:
        image = source.convert("RGB")

    width, height = image.size

    # Metadata for a pre-cropped sample,
    # not a detector prediction.
    crop = RecognitionCrop(
        page_id=str(path.relative_to(root)),
        box_id=0,
        image_path=path,
        class_id=0,
        confidence=None,
        normalized_box=(0.5, 0.5, 1.0, 1.0),
        pixel_box=(0, 0, width, height),
        expanded_box=(0, 0, width, height),
        image=image,
    )

    images = preprocess(crop, config).unsqueeze(0)

    print("\n" + "=" * 60)
    print("Category:", category)
    print("Image:", path)
    print("Character:", character)
    print("Reference IDS:", ids)
    print("Original size:", image.size)

    ids_tokens = list(ids)

    # Manually supplied reference prefixes.
    experiments = []

    for step in range(len(ids_tokens) + 1):
        prefix = ["<sos>"] + ids_tokens[:step]

        expected = (
            ids_tokens[step]
            if step < len(ids_tokens)
            else "<eos>"
        )

        experiments.append(
            ("L2R", prefix, expected)
        )

    # Reverse-direction preview.
    experiments.append(
        ("R2L", ["<eos>"], ids_tokens[-1])
    )

    for direction, prefix, expected in experiments:

        prefix_ids = [
            token_to_id[token] for token in prefix
        ]

        prefixes = torch.tensor(
            [prefix_ids],
            dtype=torch.long,
        )

        logits = runtime.teacher_forced_logits(
            images,
            prefixes,
        )

        assert logits.shape == (
            1, len(prefix), len(tokens)
        )

        row = logits[0, -1]
        probabilities = torch.softmax(row, dim=-1)
        values, indices = row.topk(5)

        print("\n----- FORWARD PASS -----")
        print("Direction:", direction)
        print("Prefix:", " ".join(prefix))
        print("Expected token:", expected)
        print("Logits shape:", tuple(logits.shape))

        candidates = []

        for rank, (value, index) in enumerate(
            zip(values, indices), start=1
        ):
            token_id = int(index)

            item = {
                "rank": rank,
                "token_id": token_id,
                "token": tokens[token_id],
                "logit": value.item(),
                "probability": probabilities[token_id].item(),
            }

            candidates.append(item)

            print(
                f"Top {rank} | "
                f"ID={token_id} | "
                f"Token={item['token']} | "
                f"Logit={item['logit']:.6f} | "
                f"P={item['probability']:.6f}"
            )

        print(
            "Top-1 matches reference:",
            candidates[0]["token"] == expected,
        )

        report.append({
            "category": category,
            "image_path": str(path),
            "character": character,
            "reference_ids": ids,
            "direction": direction,
            "prefix": prefix,
            "prefix_ids": prefix_ids,
            "expected_token": expected,
            "logits_shape": list(logits.shape),
            "top_tokens": candidates,
        })

output = Path(
    "/data/projectg4/nom-ocr-project/runs/"
    "week6_recognition/sample_inspection.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== INSPECTION SUMMARY =====")
print("Samples:", len(samples))
print("Forward passes:", len(report))
print("Report:", output)
print("SAMPLE INSPECTION: PASSED")
