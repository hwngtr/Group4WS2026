# Project WS26 — Group 4

Hán-Nôm OCR. The project localises characters on a scanned page, crops each
detected box, and recognises each crop as an Ideographic Description Sequence
(IDS).

```
scan → detect (YOLO11n) → crop → recognise (LitBTTR → IDS)
```

Weeks 1–6 of the course cover the first three stages. Alignment and
confidence-weighted training come after the midterm.

## Status

| Week | Work | State |
|---|---|---|
| 3 | single-class detector, 1280 px | done, measured |
| 4 | NakagawaLab fine-tune and error analysis | done, measured |
| 5 | IDS dictionary merge, coverage, crops | done |
| 6 | greedy LitBTTR decoding | tested, real inference next |

## Results

Detection, five-page Nakagawa test split, 1280 px:

| Model | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Week 3 detector | 0.9431 | 0.9432 | 0.9602 | 0.7004 |
| Week 4 fine-tune | 0.9949 | 0.9806 | 0.9940 | 0.8379 |

Detection, 86-page shared test set, test-only:

| Checkpoint | mAP50 | mAP50–95 |
|---|---:|---:|
| Week 3 · 1280 | 0.9488 | 0.6402 |
| Week 4 · 1280 | 0.9767 | 0.7486 |

Optional, not adopted: a 1536 px refinement of the Week 4 checkpoint adds recall
and loses precision (+0.0016 mAP50–95 at 1280 px, +17 unmatched predictions).
Its metrics stay in `evaluations/week3-week4-nakagawa-test-20261102/highres-refine-v1/`.
Running any checkpoint at 1536 px lowers every metric, so 1280 is the production
inference size.

IDS lookup coverage over 38,613 line labels: 453,227 / 460,432 characters =
98.4352 %. Coverage is dictionary lookup on transcribed text, not recognition
accuracy.

## Layout

```
week03_detection/     single-class YOLO data preparation and 1280 px training
week04_detection/     NakagawaLab fine-tune, evaluation, error review
week05_recognition/   IDS merge, text→IDS mapping, coverage, crops, audits
week06_recognition/   greedy LitBTTR decoding
tests/                unit tests for the merge and the decoder
resources/ids/        generated IDS dictionary, conflicts, unresolved, report
evaluations/          metric JSON and error tables per experiment
prepare.py            label conversion used by the Week 3 scripts
```

## Environment

```bash
cd /data/projectg4/nom-ocr-project
source .venv/bin/activate          # Python 3.12, torch 2.14, ultralytics 8.4
```

Datasets are linked, not copied: `datasets -> /data/shared/project2026`.
Treat that tree as read-only and write every artefact under this repository.

## Commands

```bash
python week03_detection/train_1280.py
python week04_detection/train_g4_week4_nakagawa.py

# regenerate the merged IDS dictionary (CJKVI wins on overlap)
python week05_recognition/week5_merge_ids.py \
    --ids resources/ids/ids_merged.tsv \
    --line-labels datasets/nomnaocr/line_labels \
    --output runs/week5_ids_full

# measure IDS coverage over all line labels
python week05_recognition/week5_ids.py \
    --ids resources/ids/ids_merged.tsv \
    --line-labels datasets/nomnaocr/line_labels \
    --output runs/week5_ids_full

# tests, no GPU needed
python -m unittest discover -s tests
```

Some Week 3–5 scripts still carry absolute `/data/projectg4/...` paths from the
run that produced their artefacts. Check the constants at the top of a script
before running it elsewhere.

## Not in this repository

Datasets, runs, checkpoints and logs are excluded by `.gitignore`. They total
tens of gigabytes and live on the group server:

- shared datasets — `/data/shared/project2026`
- detector runs and weights — `runs/`, `weights/`, `*.pt`, `*.ckpt`
- IDS source dictionaries — `resources/ids_sources/`

## Team

Group 4 — Trần Văn Đức, Nguyễn Trung Hiếu, Đỗ Minh Phú, Trần Tấn Hưng.
