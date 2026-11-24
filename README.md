
# Project WS26 — Group 4

Hán-Nôm OCR. The project localises characters on a scanned page,
crops each detected box, and recognises each crop as an
Ideographic Description Sequence (IDS).

```
Scanned page
    ↓
Character detection (YOLO11n)
    ↓
Character crops
    ↓
Recognition (LitBTTR)
    ↓
IDS decoding
    ↓
Unicode candidates
    ↓
Alignment and confidence-weighted training
```

## Status

| Week | Work | State |
|---|---|---|
| 3 | Single-class detector, 1280 px | Done, measured |
| 4 | Detector fine-tuning and error analysis | Done, measured |
| 5 | Expanded IDS, corpus coverage, unlabeled crops | Done |
| 6 | LitBTTR forward pass, logits and detector handoff | Done |
| 7 | Bidirectional decoding and full recognition pipeline | Done, validated |
| 8 | Midterm presentation | Pending |
| 9–11 | Sequence alignment | Pending |
| 12–15 | Pseudo-labeling, training and integration | Pending |

## Detection

The selected detector follows the training sequence:

```
MTHv2 → NomNaOCR → TUAT-Nakagawa
```

### Previous detection evaluation results

Five-page Nakagawa test split, 1280 px:

| Model | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Week 3 detector | 0.9431 | 0.9432 | 0.9602 | 0.7004 |
| Week 4 fine-tune | 0.9949 | 0.9806 | 0.9940 | 0.8379 |

86-page shared test set, test-only:

| Checkpoint | mAP50 | mAP50–95 |
|---|---:|---:|
| Week 3 · 1280 | 0.9488 | 0.6402 |
| Week 4 · 1280 | 0.9767 | 0.7486 |

Optional, not adopted: a 1536 px refinement of the Week 4
checkpoint adds recall and loses precision (+0.0016 mAP50–95
at 1280 px, +17 unmatched predictions).

Its metrics remain in:

`evaluations/week3-week4-nakagawa-test-20261102/highres-refine-v1/`

The selected inference size remains 1280 px.

The evaluation tables above preserve previous experiments;
they are not newly measured results for the selected detector.

## Week 5 — Recognition I

### Expanded IDS preparation

The updated Week 5 implementation uses the official expanded
IDS dictionary and vocabulary supplied by the course.

| Resource | Count |
|---|---:|
| Expanded IDS dictionary | 102,409 characters |
| IDS vocabulary | 469 tokens |

The official vocabulary order is preserved without modification.

### Corpus coverage

| Metric | Result |
|---|---:|
| Pages | 2,953 |
| Line annotations | 38,613 |
| Total character occurrences | 460,432 |
| Covered occurrences | 453,227 |
| Missing occurrences | 7,205 |
| Unique characters | 7,510 |
| Unique covered characters | 7,068 |
| Unique missing characters | 442 |
| Occurrence coverage | 98.4352% |
| Unique character coverage | 94.1145% |

Coverage measures dictionary lookup on transcribed text,
not OCR recognition accuracy.

Five Nom characters were manually inspected using zi.tools.
The verification notes are available in:

`week05_recognition/zi_tools_verification.md`

### Unlabeled detector crops

Selected page:

`Luc Van Tien/nlvnpf-0059-002.jpg`

- Detector bounding boxes: 107.
- Exported crops: 107.
- Format: RGB PNG.
- Crop expansion ratio: 1.2.
- Original detector box IDs and confidence preserved.
- No character or IDS labels assigned.
- Crop manifest and contact sheet generated.

Detector errors, including ink marks and neighboring character
strokes, are retained for later analysis.

## Week 6 — Recognition II

### Recognizer configuration

| Parameter | Value |
|---|---|
| Recognizer | LitBTTR |
| Model source | nom-ids |
| Source commit | 64be114 |
| Checkpoint | Instructor-provided litbttr.ckpt |
| IDS vocabulary | 469 |
| Model vocabulary | 472 |
| PAD token ID | 0 |
| SOS token ID | 1 |
| EOS token ID | 2 |
| Image size | 128 × 128 |
| Image format | RGB |
| Resize method | Bilinear |
| Invert | True |
| Pixel normalization | [0, 1] |
| Crop expansion ratio | 1.2 |

The checkpoint was copied into the group workspace and
verified against the shared original using SHA256.

### Logits and forward-pass inspection

The official logits tutorial notebook was executed successfully.

The recognizer was inspected using manually supplied prefixes,
softmax probabilities and Top-5 token predictions.

| Sample | Reference IDS | Matching Top-1 predictions |
|---|---|---:|
| 林 | ⿰木木 | 5/5 |
| 𫝹 | ⿱人⿱⿱一一心 | 9/9 |

Both left-to-right and right-to-left prediction directions
were inspected.

- SOS starts left-to-right prediction.
- EOS starts right-to-left prediction.
- Only the first token of the reverse direction was inspected.

These results describe model behaviour on two selected samples
with reference prefixes, not overall recognition accuracy.

### Detector handoff

The existing YOLO predictions were reorganised to preserve
the relative path of each source page and the original
detector-row box ID.

| Metric | Result |
|---|---:|
| Source pages | 2,953 |
| Detector label files | 2,953 |
| Total detector boxes | 472,338 |
| Missing label files | 0 |
| Duplicate mappings | 0 |
| Empty detection pages | 0 |

Original bounding box coordinates, confidence values and
detector-row order were preserved.

### One-page recognition inspection

Selected page:

`Luc Van Tien/nlvnpf-0059-002.jpg`

| Metric | Result |
|---|---:|
| Detector boxes | 107 |
| Processed crops | 107 |
| Vocabulary logits per crop | 472 |
| Top-k | 5 |
| JSONL report records | 107 |
| Total reported token candidates | 535 |

Crops are expanded around the original box centre and
clipped to the page boundary according to the Week 6 contract.

The recognizer was run with an SOS prefix to inspect the
first predicted token of every crop.

No complete IDS sequences or character labels were generated
for these detector crops.

### Observations and limitations

- Some detector boxes contain ink marks instead of characters.
- Some crops contain strokes from neighboring characters.
- The recognizer can assign high token probabilities to
  incorrect detector crops.
- High detector confidence or token probability does not
  guarantee a correct character prediction.
- Detector predictions are retained without manual correction.

Teacher-forced argmax is not a complete inference decoder:
autoregressive decoding must feed previous predictions back
into the prefix and continue until a stopping condition.

Full IDS decoding is deferred to Week 7.

## Week 7 - Recognition III

### Decoder verification

| Test | Result |
|---|---|
| Greedy fixtures | 4/4 passed |
| Bidirectional fixtures | 4/4 passed |
| Batch decoding | Passed |
| Reference L2R token match | 10/10 |
| Reference R2L token match | 10/10 |
| Reference final token match | 10/10 |

### Recognition configuration

- Recognizer: LitBTTR.
- Bidirectional greedy decoding with cross-scoring.
- Vocabulary: 472 tokens.
- Batch size: 16.
- Maximum decoding length: 63.
- Length normalization alpha: 1.0.
- Existing YOLO predictions reused.
- Crops generated in memory.
- Token sequences deduplicated before Unicode lookup.

### Full pipeline results

| Metric | Result |
|---|---:|
| Pages processed | 2,953 |
| Input detector boxes | 472,338 |
| Recognition records | 472,338 |
| Missing boxes | 0 |
| Duplicate box IDs | 0 |
| Single candidate | 378,697 |
| Ambiguous | 50,048 |
| Unmatched | 43,593 |
| Direction agreement | 320,241 |
| L2R wins on disagreement | 72,061 |
| R2L wins on disagreement | 80,036 |
| L2R maximum-length cases | 9 |
| R2L maximum-length cases | 2 |

At least one Unicode candidate was found for 90.77% of
detector boxes. This is dictionary match coverage, not OCR
recognition accuracy.

### Validation and demo

- All 2,953 pages validated.
- All 472,338 detector boxes preserved.
- Output checksums verified.
- Directional scores and Unicode mappings verified.
- Interactive HTML page-level demo completed.
- Full pipeline validation: PASSED.

### Source files

- week7_greedy.py
- test_week7_greedy.py
- week7_bidirectional.py
- test_week7_bidirectional.py
- week7_compare_reference.py
- week7_ids_lookup.py
- week7_inference.py
- week7_contact_sheet.py
- week7_pipeline.py
- week7_full.sbatch
- validate_week7.py
- week7_demo.py
- week7_finalize.py

### Limitations

- Detector errors propagate into recognition.
- Ambiguous Unicode candidates are preserved.
- Unmatched IDS predictions are preserved.
- Ground-truth alignment has not been performed.
- Recognition accuracy has not been measured.
- Full beam-search ablation has not been performed.

Generated predictions, checkpoints and private configuration
remain outside Git.

Midterm presentation preparation is pending.


## Repository layout

```
week03_detection/
    Single-class YOLO data preparation and training

week04_detection/
    Detector fine-tuning, evaluation and error analysis

week05_recognition/
    week5_expanded_ids.py
    week5_export_unlabeled_crops.py
    zi_tools_verification.md
    Earlier IDS merge and crop implementations

week06_recognition/
    week6_inspect_samples.py
    week6_inspect_nom.py
    week6_prepare_handoff.py
    week6_export_crops.py
    week6_inspect_page.py
    week6_contact_sheet.py
    week6_finalize.py
    Earlier greedy decoding implementation

tests/
    Existing unit tests for IDS processing and decoding

resources/ids/
    Earlier generated IDS resources and reports

evaluations/
    Detection metrics and error analysis

prepare.py
    Label conversion used by detection scripts
```

## Environment

Detection environment:

```bash
cd /data/projectg4/nom-ocr-project
source .venv/bin/activate
```

Recognition environment:

- Course checkout: `/data/projectg4/project-ws2026-week6`
- PyTorch: 2.7.1+cu126
- Torchvision: 0.22.1+cu126
- PyTorch Lightning: 2.5.6
- Einops: 0.8.2
- Pandas: 3.1.1
- Torchmetrics: 1.9.0

Install recognition dependencies from the compatible
course checkout:

```bash
uv sync --group recognition
```

The recognizer source is pinned to commit `64be114`.

The private recognition configuration is stored outside
the Git repository.

Shared datasets are read-only:

`/data/shared/project2026`

Some scripts contain absolute group workspace paths.
Review these paths before running the scripts elsewhere.

## Commands

### Detection

```bash
python week03_detection/train_1280.py
python week04_detection/train_g4_week4_nakagawa.py
```

### Week 6 recognition

Run from the group repository using the recognition environment.

```bash
cd /data/projectg4/nom-ocr-project

PYTHON=/data/projectg4/project-ws2026-week6/.venv/bin/python

$PYTHON week06_recognition/week6_prepare_handoff.py

$PYTHON week06_recognition/week6_export_crops.py \
    --page "Luc Van Tien/nlvnpf-0059-002.jpg"

$PYTHON week06_recognition/week6_inspect_samples.py

$PYTHON week06_recognition/week6_inspect_nom.py

$PYTHON week06_recognition/week6_inspect_page.py \
    --page "Luc Van Tien/nlvnpf-0059-002.jpg" \
    --batch-size 4

$PYTHON week06_recognition/week6_contact_sheet.py

$PYTHON week06_recognition/week6_finalize.py
```

These commands require the prepared checkpoint, private
configuration and detector predictions.

The crop export command expects a new output directory.

Run model inference within an appropriate Slurm allocation.
Exit interactive Slurm sessions immediately after use.

### Existing tests

```bash
python -m unittest discover -s tests
```

## Generated deliverables

Week 5:

- Expanded IDS converter and coverage report.
- Per-occurrence OOV location report.
- zi.tools verification notes.
- Unlabeled crops, manifest and contact sheet.

Week 6:

- Executed logits tutorial notebook.
- Chinese and Nom inspection reports.
- Complete detector handoff.
- One-page crop manifest.
- Per-box Top-5 token JSONL report.
- Contact sheet with Top-1 token predictions.
- Week 6 summary report.

Generated outputs are retained on the group server.

## Not in this repository

The following resources remain outside Git:

- Shared datasets.
- Model weights and checkpoints.
- Generated predictions and recognition reports.
- Generated crop images and contact sheets.
- Private configuration files.
- Python virtual environments.
- Training and inference logs.
- IDS source dictionaries.

## Team

Group 4 — Trần Văn Đức, Nguyễn Trung Hiếu,
Đỗ Minh Phú, Trần Tấn Hưng.
