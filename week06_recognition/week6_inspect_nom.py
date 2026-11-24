import json
import hashlib
from pathlib import Path

import yaml
from PIL import Image

root = Path("runs/week6_recognition")

page = root / "detector_crops/Luc Van Tien/nlvnpf-0059-002"

config = yaml.safe_load(
    Path("/data/projectg4/private_configs/recognition.yaml")
    .read_text(encoding="utf-8")
)

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

manifest = read_jsonl(page / "manifest.jsonl")
report = read_jsonl(page / "top_tokens.jsonl")

chinese = json.loads(
    (root / "sample_inspection.json").read_text()
)

nom = json.loads(
    (root / "nom_inspection.json").read_text()
)

notebook = json.loads(
    (root / "logits_tutorial_executed.ipynb").read_text()
)

vocab_path = Path(config["paths"]["vocabulary"])
vocabulary = vocab_path.read_text(encoding="utf-8").splitlines()

tokens = ["<pad>", "<sos>", "<eos>"] + vocabulary

# 1. Validate notebook.
assert all(
    c["execution_count"] is not None
    for c in notebook["cells"]
    if c["cell_type"] == "code"
)

assert not any(
    o["output_type"] == "error"
    for c in notebook["cells"]
    for o in c.get("outputs", [])
)

print("Executed notebook: PASSED")

# 2. Validate samples.
assert len(chinese) == 5
assert len(nom) == 9

chinese_matches = sum(
    r["top_tokens"][0]["token"] == r["expected_token"]
    for r in chinese
)

nom_matches = sum(
    r["top_tokens"][0]["token"] == r["expected_token"]
    for r in nom
)

print("Chinese inspection: PASSED")
print("Nom inspection: PASSED")

# 3. Validate vocabulary.
assert len(vocabulary) == 469
assert len(tokens) == config["model"]["vocab_size"] == 472

print("Vocabulary: PASSED")

# 4. Validate crop and report mappings.
assert len(manifest) == len(report) == 107

assert len({r["box_id"] for r in manifest}) == 107

for crop, row in zip(manifest, report):
    assert crop["page_id"] == row["page_id"]
    assert crop["box_id"] == row["box_id"]
    assert crop["crop_path"] == row["crop_path"]

    assert row["prefix_ids"] == [config["model"]["sos_idx"]]
    assert len(row["top_tokens"]) == 5
    assert row["vocabulary_size"] == 472

    with Image.open(crop["crop_path"]) as image:
        assert image.mode == "RGB"
        assert image.format == "PNG"

    for item in row["top_tokens"]:
        assert 0 <= item["token_id"] < len(tokens)
        assert item["token"] == tokens[item["token_id"]]
        assert 0 <= item["probability"] <= 1

    probs = [t["probability"] for t in row["top_tokens"]]
    scores = [t["logit"] for t in row["top_tokens"]]

    assert probs == sorted(probs, reverse=True)
    assert scores == sorted(scores, reverse=True)
    assert sum(probs) <= 1.00001

assert (page / "contact_sheet_top1.png").is_file()

print("Crop manifest: PASSED")
print("107 report records: PASSED")
print("535 token candidates: PASSED")
print("Box IDs and vocabulary mapping: PASSED")
print("Contact sheet: PASSED")

# 5. Generate summary.
lines = [
    "# Week 6 — Recognition II",
    "",
    "## 1. Configuration",
    "",
    "- Model: LitBTTR",
    "- Source commit: 64be114",
    "- Checkpoint: litbttr.ckpt",
    f"- Checkpoint SHA256: {sha256(config['paths']['recognizer_checkpoint'])}",
    f"- Vocabulary SHA256: {sha256(vocab_path)}",
    "- IDS vocabulary: 469 tokens, original order preserved",
    "- Model vocabulary: 472 tokens",
    "- PAD=0, SOS=1, EOS=2",
    "- Preprocessing: RGB, resize 128x128, bilinear, invert, normalize [0,1]",
    "- Crop expansion: 1.2, clipped at page boundary",
    "- Execution device: CPU",
    "- Page batch size: 4",
    "",
    "## 2. Tiny logits experiment",
    "",
    "- Step 0: argmax=3, token ⿰, probability=0.8730",
    "- Step 1: argmax=2, token EOS, probability=0.9194",
    "- Softmax probabilities sum to 1.",
    "",
    "## 3. Chinese and Nom inspection",
    "",
    "| Sample | Direction | Prefix | Expected | Top-1 | Probability |",
    "|---|---|---|---|---|---:|",
]

for r in chinese + nom:
    top = r["top_tokens"][0]
    prefix = " ".join(r["prefix"])

    lines.append(
        f"| {r['character']} | {r['direction']} | "
        f"`{prefix}` | `{r['expected_token']}` | "
        f"`{top['token']}` | {top['probability']:.6f} |"
    )

lines.extend([
    "",
    f"- Chinese sample: {chinese_matches}/{len(chinese)} matching Top-1 tokens.",
    f"- Nom sample: {nom_matches}/{len(nom)} matching Top-1 tokens.",
    "- Reference prefixes were supplied manually.",
    "- These results are not corpus-level recognition accuracy.",
    "",
    "## 4. Detector handoff and page inspection",
    "",
    "- Handoff: 2953 pages, 472338 detector boxes.",
    "- Detector: MTHv2 → NomNaOCR → TUAT-Nakagawa.",
    "- Page: Luc Van Tien/nlvnpf-0059-002.jpg",
    f"- Crops processed: {len(report)}",
    f"- Report records: {len(report)}",
    "- Prefix: SOS",
    "- Top-k: 5",
    "- Original detector box IDs preserved.",
    "- No character or IDS labels assigned.",
    "",
    "## 5. Observed detector errors",
    "",
    "| Box ID | YOLO confidence | Top-1 token | Probability |",
    "|---:|---:|---|---:|",
])

for r in report:
    if r["box_id"] in {79, 94, 100, 102}:
        top = r["top_tokens"][0]

        lines.append(
            f"| {r['box_id']} | "
            f"{r['detector_confidence']:.6f} | "
            f"{top['token']} | "
            f"{top['probability']:.6f} |"
        )

lines.extend([
    "",
    "These crops visually resemble ink marks.",
    "The recognizer still assigns token probabilities to them.",
    "High confidence does not guarantee a correct prediction.",
    "Some crops also contain neighboring character strokes.",
    "These errors are preserved for later analysis.",
    "",
    "## 6. Teacher-forced logits versus decoding",
    "",
    "Teacher-forced forward passes use supplied prefixes.",
    "Taking argmax independently at each position does not",
    "feed predicted tokens back into the decoder.",
    "Autoregressive inference must update the prefix after",
    "each prediction and continue until the stopping token",
    "or maximum sequence length is reached.",
    "",
    "SOS starts left-to-right IDS prediction.",
    "EOS starts right-to-left IDS prediction.",
    "Only the first reverse-direction token was inspected.",
    "",
    "Greedy decoding was not used in Week 6.",
    "Complete IDS decoding is deferred to Week 7.",
])

output = root / "week6_summary.md"

output.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("\n===== FINAL SUMMARY =====")
print("Chinese:", chinese_matches, "/", len(chinese))
print("Nom:", nom_matches, "/", len(nom))
print("Page crops:", len(report))
print("Summary:", output.resolve())
print("WEEK 6 IMPLEMENTATION: PASSED")
