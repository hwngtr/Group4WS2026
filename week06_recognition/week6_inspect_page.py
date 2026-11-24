import json
from pathlib import Path
from dataclasses import replace

import torch
from PIL import Image

from nom_ocr_lab.recognition import (
    load_vocabulary,
    load_expanded_ids,
)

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

vocabulary = load_vocabulary(config.paths["vocabulary"])
dictionary = load_expanded_ids(config.paths["expanded_ids"])

tokens = ["<pad>", "<sos>", "<eos>"] + vocabulary
token_to_id = {t: i for i, t in enumerate(tokens)}

assert len(tokens) == config.model["vocab_size"]

root = Path(
    "/data/shared/project2026/tkh-mth2k2-crops/TKH/images"
)

# Known Nom character candidates.
nom_chars = [
    "𫝹",
    "𡛔", "𦖑", "𡦂", "𣎃", "𠽮",
    "𠊛", "𡗶", "𠬠", "𠄩", "𠀧", "𡥵",
]

candidates = {}
sample = None

for path in root.rglob("*"):
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        continue

    char = path.stem.rsplit("_", 1)[-1]

    if len(char) != 1 or char not in dictionary:
        continue

    ids = dictionary[char]

    if not ids or not all(t in token_to_id for t in ids):
        continue

    if ord(char) >= 0x20000:
        candidates.setdefault(char, path)

    if char in nom_chars:
        sample = (char, ids, path)
        break

if sample is None:
    print("No known Nom sample found.")
    print("Other candidates for manual verification:")

    for char, path in list(candidates.items())[:30]:
        print(char, dictionary[char], path.name)

    raise SystemExit(1)

char, ids, path = sample

with Image.open(path) as source:
    image = source.convert("RGB")

width, height = image.size

print("===== NOM SAMPLE =====")
print("Character:", char)
print("Codepoint:", f"U+{ord(char):X}")
print("Reference IDS:", ids)
print("Image:", path)
print("Original size:", image.size)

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

print("\n===== LOADING RECOGNIZER =====")

runtime = RecognizerRuntime(config)

print("Checkpoint loaded successfully")

ids_tokens = list(ids)
experiments = []

# Left-to-right reference prefixes.
for step in range(len(ids_tokens) + 1):
    prefix = ["<sos>"] + ids_tokens[:step]

    expected = (
        ids_tokens[step]
        if step < len(ids_tokens)
        else "<eos>"
    )

    experiments.append(("L2R", prefix, expected))

# Reverse-direction preview.
experiments.append(
    ("R2L", ["<eos>"], ids_tokens[-1])
)

report = []

for direction, prefix, expected in experiments:

    prefix_ids = [token_to_id[t] for t in prefix]

    prefixes = torch.tensor(
        [prefix_ids],
        dtype=torch.long,
    )

    logits = runtime.teacher_forced_logits(
        images, prefixes
    )

    assert logits.shape == (
        1, len(prefix), len(tokens)
    )

    assert torch.isfinite(logits).all()

    row = logits[0, -1]
    probabilities = torch.softmax(row, dim=-1)
    values, indices = row.topk(5)

    print("\n===== FORWARD PASS =====")
    print("Direction:", direction)
    print("Prefix:", " ".join(prefix))
    print("Expected token:", expected)
    print("Logits shape:", tuple(logits.shape))

    top_tokens = []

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

        top_tokens.append(item)

        print(
            f"Top {rank} | "
            f"ID={token_id} | "
            f"Token={item['token']} | "
            f"Logit={item['logit']:.6f} | "
            f"P={item['probability']:.6f}"
        )

    matched = top_tokens[0]["token"] == expected

    print("Top-1 matches reference:", matched)

    report.append({
        "category": "Nom",
        "character": char,
        "image_path": str(path),
        "reference_ids": ids,
        "direction": direction,
        "prefix": prefix,
        "prefix_ids": prefix_ids,
        "expected_token": expected,
        "logits_shape": list(logits.shape),
        "top_tokens": top_tokens,
        "top1_matches_reference": matched,
    })

output = Path(
    "/data/projectg4/nom-ocr-project/runs/"
    "week6_recognition/nom_inspection.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== NOM INSPECTION SUMMARY =====")
print("Character:", char)
print("Reference IDS:", ids)
print("Forward passes:", len(report))
print("Top-1 matches:", sum(
    r["top1_matches_reference"] for r in report
))
print("Report:", output)
print("NOM INSPECTION: PASSED")
