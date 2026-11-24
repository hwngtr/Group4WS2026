"""Generate the final Week 7 recognition report."""

import json
from pathlib import Path

ROOT = Path("/data/projectg4/nom-ocr-project")
OUTPUT = ROOT / "runs/week7_recognition"
FULL = OUTPUT / "full_v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


summary = read_json(FULL / "summary.json")
validation = read_json(FULL / "validation.json")

reference = read_json(
    OUTPUT / "reference_comparison.json"
)

lookup = read_json(
    OUTPUT / "reference_unicode_lookup.json"
)

sample = read_json(
    OUTPUT / "pages/Luc Van Tien/"
    "nlvnpf-0059-002/summary.json"
)

demo = OUTPUT / "demo/nlvnpf-0059-002_demo.html"

assert validation["status"] == "PASSED"
assert validation["summary"] == summary
assert summary["pages"] == 2953
assert summary["input_boxes"] == 472338
assert summary["output_records"] == 472338
assert validation["missing_boxes"] == 0
assert validation["duplicate_box_ids"] == 0

assert len(reference) == 10
assert all(r["chosen_match"] for r in reference)
assert all(r["l2r_match"] for r in reference)
assert all(r["r2l_match"] for r in reference)

assert len(lookup) == 10
assert sample["output_records"] == 107
assert demo.is_file()

n = summary["output_records"]


def pct(value, denominator=n):
    return f"{100 * value / denominator:.2f}%"


matched = (
    summary["single_candidate"]
    + summary["ambiguous"]
)

disagree = (
    summary["l2r_wins"]
    + summary["r2l_wins"]
)

report = f"""# Week 7 — Recognition III

## 1. Objectives

- Implement greedy autoregressive decoding.
- Implement bidirectional decoding and cross-scoring.
- Compare predictions with the reference notebook.
- Deduplicate token sequences.
- Map IDS strings to Unicode candidates.
- Run the complete detector-to-recognizer pipeline.

## 2. Decoder verification

| Test | Result |
|---|---|
| Greedy fixtures | 4/4 passed |
| Bidirectional fixtures | 4/4 passed |
| Batch decoding | Passed |
| Reference L2R token match | 10/10 |
| Reference R2L token match | 10/10 |
| Reference final token match | 10/10 |

Fixture results were recorded during implementation.

## 3. Recognition configuration

- Recognizer: LitBTTR.
- Vocabulary: 472 tokens, including PAD, SOS and EOS.
- Input: RGB, 128 x 128, inverted and normalized.
- Crop expansion: 1.2, clipped to page boundaries.
- Batch size: 16.
- Maximum decoding steps: 63.
- Length normalization alpha: 1.0.
- Both directions use own and cross log-probabilities.

## 4. One-page experiment

Page: Luc Van Tien/nlvnpf-0059-002.jpg

| Metric | Result |
|---|---:|
| Input boxes | {sample["input_boxes"]} |
| Output records | {sample["output_records"]} |
| Unique sequences | {sample["unique_sequences"]} |
| Single candidate | {sample["single_candidate"]} |
| Ambiguous | {sample["ambiguous"]} |
| Unmatched | {sample["unmatched"]} |

## 5. Full pipeline results

The existing detector predictions were reused.
Character crops were generated in memory.
No detector retraining or manual box correction was applied.

| Metric | Result |
|---|---:|
| Pages | {summary["pages"]:,} |
| Empty pages | {summary["empty_pages"]} |
| Input boxes | {summary["input_boxes"]:,} |
| Output records | {n:,} |
| Missing boxes | {validation["missing_boxes"]} |
| Duplicate box IDs | {validation["duplicate_box_ids"]} |

### Unicode lookup

| Category | Count | Share |
|---|---:|---:|
| Single candidate | {summary["single_candidate"]:,} | {pct(summary["single_candidate"])} |
| Ambiguous | {summary["ambiguous"]:,} | {pct(summary["ambiguous"])} |
| Unmatched | {summary["unmatched"]:,} | {pct(summary["unmatched"])} |
| At least one candidate | {matched:,} | {pct(matched)} |

### Bidirectional decoding

| Category | Count | Share |
|---|---:|---:|
| Direction agreement | {summary["direction_agreement"]:,} | {pct(summary["direction_agreement"])} |
| L2R wins on disagreement | {summary["l2r_wins"]:,} | {pct(summary["l2r_wins"])} |
| R2L wins on disagreement | {summary["r2l_wins"]:,} | {pct(summary["r2l_wins"])} |

Among disagreeing hypotheses:

- L2R wins: {pct(summary["l2r_wins"], disagree)}.
- R2L wins: {pct(summary["r2l_wins"], disagree)}.

Maximum-length cases:

- L2R: {summary["l2r_not_stopped"]}.
- R2L: {summary["r2l_not_stopped"]}.

## 6. Validation

- All 2,953 pages accounted for.
- All 472,338 detector boxes preserved.
- No missing or duplicate box IDs.
- Output and detector-label checksums verified.
- Directional scores and winning hypotheses verified.
- IDS composition and Unicode lookup verified.

Validation status: PASSED.

## 7. Observations and limitations

- Some detector boxes contain ink marks or partial characters.
- Detector errors propagate into recognition.
- Different Unicode characters may share the same IDS.
- Unmatched predictions are preserved.
- Dictionary matching is not OCR accuracy.
- Ground-truth text alignment has not been performed.
- Full beam-search ablation has not been performed.

## 8. Demonstration

An interactive HTML demo displays the original page,
detector bounding boxes, predicted IDS, Unicode candidates,
detector confidence and both directional scores.

Demo: demo/nlvnpf-0059-002_demo.html

## 9. Deliverables

- Greedy and bidirectional decoder implementations.
- Fixture tests.
- Executed reference notebook and comparison report.
- IDS deduplication and Unicode lookup.
- Full per-box recognition output.
- Validation report.
- Contact sheets and interactive HTML demo.

Generated predictions, checkpoints and private configurations
remain outside Git.

## 10. Conclusion

The detection-to-recognition pipeline has been implemented
and validated over the complete detector handoff.

The next stage is alignment with ground-truth text.
"""

path = OUTPUT / "week7_summary.md"

path.write_text(report, encoding="utf-8")

print(report)
print("Saved:", path)
print("WEEK 7 FINAL REPORT: PASSED")
