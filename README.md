# Group 4 Nôm OCR rebuild, WS 2026

This repository rebuilds Weeks 1 to 7 of the Nôm OCR course: detection, IDS recognition and bidirectional decoding. It lives at `/home/projectg4/alternativ` and leaves the group's earlier `nom-ocr-project` untouched.

GitHub: https://github.com/hwngtr/Group4WS2026 (private, shared with the teaching staff).

## Layout

The course rules split code from data. Hand-written code stays under `/home`. Run outputs stay under `/data`.

```text
/home/projectg4/alternativ/          # this repository
├── configs/                         # example configuration only
├── notebooks/                       # executed notebooks
├── src/nom_ocr_alt/                 # detection, distances, crops, ids, decoding
├── tests/
├── scripts/                         # command line entry points and Slurm scripts
├── slides/                          # Slidev decks for the midterm and the weekly progress slides
└── reports/                         # small text and JSON results, by week

/data/projectg4/alternativ/lab-exercise/    # LAB_WORKSPACE
├── datasets/                        # MTH, Nakagawa and NomNaOCR views, recognition crops
├── models/                          # detector weights, recognizer checkpoint, nom-ids clone
├── metrics/                         # COCO metrics, IDS coverage, dictionary provenance
├── predictions/                     # Week 4 handoff, Week 5 page, Week 6 logits, Week 7 decoding
└── logs/                            # Slurm stdout and stderr
```

`.gitignore` excludes `datasets/`, `models/`, `predictions/`, `logs/`, `metrics/`, checkpoints, weights, images and `private_configs/`. The resolved recognizer configuration is `/data/projectg4/alternativ/private_configs/recognition.yaml` (mode 600). It is never committed.

## Progress by week

| Week | Work | Result |
| --- | --- | --- |
| 1 | Orientation | 5 verified page triplets and overlays (job 2911) |
| 2 | EDA and edit distance | 2,953 pages audited, with Hamming, Levenshtein, OSA, LCS and CER (job 2929) |
| 3 | Detection on MTH | mAP50 0.9617 and mAP50-95 0.6749 on the MTH1000 test set (jobs 3216, 3217) |
| 4 | Fine-tune on Nôm | Nakagawa test mAP50 0.9940 and mAP50-95 0.8707, 86-page set 0.7826, 467,276 boxes handed off (jobs 3218, 3219, 3221, 3224) |
| 5 | IDS and crops | 98.44% IDS coverage, 100% of ideographs, 97 crops with manifests (jobs 3225, 3233, 3234) |
| 6 | Recognizer logits | 194 top-5 records. L2R picks an operator on 76 of 97 boxes, R2L on 0 (job 3232) |
| 7 | Bidirectional decoding | 467,276 boxes in 36 minutes, 80.22% single candidate, beam agreement 42 of 50 (jobs 3243, 3246) |

## Reproduce a week

Each Slurm script in `scripts/` takes `LAB_WORKSPACE` and `COURSE_REPOSITORY` from your shell and takes the repository root from `SLURM_SUBMIT_DIR`, so submit from the repository root. The scripts add both source trees to `PYTHONPATH` and use the shared course virtualenv. Pass the log paths at submit time:

```bash
export LAB_WORKSPACE=/data/projectg4/alternativ/lab-exercise
export COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6
mkdir -p "$LAB_WORKSPACE/logs"
sbatch --output="$LAB_WORKSPACE/logs/%x-%j.out" --error="$LAB_WORKSPACE/logs/%x-%j.err" scripts/<job>.sbatch
```

Run the tests with:

```bash
cd /home/projectg4/alternativ
COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6 PYTHONPATH=src:$COURSE_REPOSITORY/src \
  /data/projectg4/project-ws2026-week6/.venv/bin/python -m pytest tests -q
```

## Slides

Two Slidev decks live in `slides/`. `midterm/` holds the Week 8 talk. `progress/` holds the weekly progress slides. Each deck has its own `package.json`. Run `pnpm install` and then `pnpm dev` inside the deck directory.

## Sources

- Course repository: `ntcuong2103/project-ws2026` (handouts, `nom_ocr_lab` utilities, fixtures and the bundled `nom-ids` dictionary).
- Recognizer code: `ntcuong2103/nom-ids`, branch `project-2026`, commit `64be114`, including the reference notebook `evaluate.ipynb`.
- Week 5 readings: Morioka, "CHISE: Character Processing Based on Character Ontology" (2008), and Zhang et al., "Radical analysis network for zero-shot learning in printed Chinese character recognition" (2018).

## What we leave out

- The Week 5 crop export covers one page, not the full 467,276-box tree. A full tree would fill the shared disk and would not add evidence. The exporter runs on any page tree.
- Smaller demo detector runs keep labels only. The canonical Week 4 handoff keeps its overlays, 2,953 images rendered from the label tree by `scripts/week04_render_overlays.py`.
- We do not merge the IDS sources again. The lecturer's `ids_exp.txt` already merges CJKVI (authoritative) with YiBai (fallback only). `scripts/week05_merge_provenance.py` records the evidence: all 88,937 shared characters match a CJKVI-only expansion, and the merge adds 9 Extension G characters across 94 corpus positions.
