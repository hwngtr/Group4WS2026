"""Execute the reference notebook and compare our decoder."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path("/data/projectg4/nom-ocr-project")
MODEL = Path("/data/projectg4/models/nom-ids")
OUTPUT = ROOT / "runs/week7_recognition"

OUTPUT.mkdir(parents=True, exist_ok=True)

datasets = MODEL / "datasets"

if not datasets.exists():
    datasets.symlink_to("/data/shared/project2026")

nb = nbformat.read(
    MODEL / "evaluate.ipynb",
    as_version=4,
)

# Remove the hard-coded GPU ID from the notebook copy.
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.source = "\n".join(
            line for line in cell.source.splitlines()
            if 'os.environ["CUDA_VISIBLE_DEVICES"]' not in line
        )

# Fix imports for the current nom_ids_ocr package.
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.source = cell.source.replace(
            "from data import ImageDataModule, SeqVocab",
            "from nom_ids_ocr.data import ImageDataModule, SeqVocab"
        ).replace(
            "from lit_trainer import LitBTTR",
            "from nom_ids_ocr.lit_trainer import LitBTTR"
        ).replace(
            "from model.utils import to_tgt_output",
            "from nom_ids_ocr.model.utils import to_tgt_output"
        )

# Make the model source and our decoder importable.
nb.cells.insert(0, nbformat.v4.new_code_cell("""
import sys

sys.path.insert(0, "/data/projectg4/models/nom-ids")
sys.path.insert(0, "/data/projectg4/models/nom-ids/nom-ids-ocr/src")
sys.path.insert(0, "/data/projectg4/nom-ocr-project/week07_recognition")
"""))

# Compare on exactly the same images as the reference.
nb.cells.append(nbformat.v4.new_code_cell("""
import json
from pathlib import Path
from dataclasses import asdict

from week7_bidirectional import bidirectional_decode_batch

assert imgs.is_cuda, "GPU was not allocated"

with torch.no_grad():

    image_mask = torch.zeros(
        imgs.shape[0],
        *imgs.shape[2:],
        dtype=torch.long,
        device=imgs.device,
    )

    feature, mask = model.bttr.encoder(
        imgs, image_mask
    )

    def teacher_forced_logits(indices, prefixes):
        index = torch.tensor(
            indices,
            dtype=torch.long,
            device=feature.device,
        )

        target = torch.tensor(
            prefixes,
            dtype=torch.long,
            device=feature.device,
        )

        return model.bttr.decoder(
            feature[index],
            mask[index],
            target,
        )

    def next_token_logits(indices, prefixes):
        return teacher_forced_logits(
            indices, prefixes
        )[:, -1, :]

    ours = bidirectional_decode_batch(
        next_token_logits,
        teacher_forced_logits,
        list(range(len(imgs))),
        sos_idx=SOS,
        eos_idx=EOS,
        pad_idx=PAD,
        max_length=40,
        alpha=1.0,
    )

records = []

for i, (ref, actual) in enumerate(zip(results, ours)):

    chosen_match = actual["tokens"] == ref["seq"]
    l2r_match = actual["l2r"].tokens == ref["l2r"]["seq"]
    r2l_match = actual["r2l"].tokens == ref["r2l"]["seq"]

    record = {
        "image_index": i,
        "reference_tokens": ref["seq"],
        "our_tokens": actual["tokens"],
        "reference_best": ref["best"],
        "our_best": actual["best"],
        "chosen_match": chosen_match,
        "l2r_match": l2r_match,
        "r2l_match": r2l_match,
        "agreement": actual["agreement"],
        "l2r": asdict(actual["l2r"]),
        "r2l": asdict(actual["r2l"]),
        "reference_scores": {
            d: {
                k: ref[d][k]
                for k in ("own", "cross", "score")
            }
            for d in ("l2r", "r2l")
        },
    }

    records.append(record)

    print(
        f"Crop {i:02d}: "
        f"chosen={chosen_match}, "
        f"L2R={l2r_match}, "
        f"R2L={r2l_match}"
    )

n = len(records)

assert n > 0 and n == len(imgs) == len(results)

chosen = sum(r["chosen_match"] for r in records)
left = sum(r["l2r_match"] for r in records)
right = sum(r["r2l_match"] for r in records)

output = Path(
    "/data/projectg4/nom-ocr-project/"
    "runs/week7_recognition/reference_comparison.json"
)

output.write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("=" * 50)
print(f"FINAL TOKEN MATCH: {chosen}/{n}")
print(f"L2R TOKEN MATCH:   {left}/{n}")
print(f"R2L TOKEN MATCH:   {right}/{n}")
print("=" * 50)

assert chosen == left == right == n, "Token mismatch"

print("REFERENCE COMPARISON: PASSED")
"""))

try:
    NotebookClient(
        nb,
        timeout=1800,
        kernel_name="nom-week6",
        resources={
            "metadata": {
                "path": str(MODEL)
            }
        },
    ).execute()

finally:
    path = OUTPUT / "evaluate_executed.ipynb"
    nbformat.write(nb, path)

    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                print(out.text, end="")

    print("\nNotebook saved:", path)
