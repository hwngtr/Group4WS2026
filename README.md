# Group 4 — Nôm OCR Alternative Rebuild (WS 2026)

Clean from-scratch rebuild of Weeks 1–7 (leading into the Week 8 Midterm), built inside
`/home/projectg4/alternativ` without modifying Group 4's original `nom-ocr-project` baseline.

## Layout

Code and data live in different places, as the course workspace rules require: everything
written by hand is under `/home`, and everything produced by a run is under `/data`.

```text
/home/projectg4/alternativ/          # this repository: code, scripts, tests, reports
├── configs/                         # example/template configuration only
├── notebooks/                       # executed notebooks (deliverables)
├── src/nom_ocr_alt/                 # detection, distances, crops, ids, decoding, recognizer inspection
├── tests/
├── scripts/                         # CLI entry points and Slurm job scripts
├── slides/                          # Slidev decks: midterm talk and weekly progress
└── reports/                         # small text/JSON results, per week

/data/projectg4/alternativ/lab-exercise/    # LAB_WORKSPACE
├── datasets/                        # MTH, Nakagawa, NomNaOCR boxes, recognition crops
├── models/                          # Week 3/4 weights, recognizer checkpoint, nom-ids clone
├── metrics/                         # COCO metrics, IDS coverage and dictionary provenance
├── predictions/                     # detector label trees, Week 5 page, Week 6 logits
└── logs/                            # Slurm stdout/stderr
```

Nothing under `lab-exercise/` is committed: `.gitignore` excludes `datasets/`, `models/`,
`predictions/`, `private_configs/`, checkpoints, weights and images. The private resolved
configuration lives in `/data/projectg4/alternativ/private_configs/recognition.yaml` and is
never committed.

## Weekly Progress

| Week | Topic | Status | Key Artifact / Benchmark |
| --- | --- | --- | --- |
| 1 | Orientation & 5-page sample | Done | Slurm job `2911`, 5 verified triplets + overlays in `reports/week01/` |
| 2 | Foundations: EDA & Edit Distance | Done | `src/nom_ocr_alt/distances.py` (5/5 tests), Slurm job `2929`, `reports/week02/eda_audit.json` |
| 3 | Detection I: MTH1200/1000 baseline + ablations | Done | Job `3216` (20 epochs, imgsz 1280, batch 4, 10GB MIG slice); MTH1000 test P=0.9824/R=0.9449/mAP50=0.9617/mAP50–95=0.6749 vs COCO 0.2251/0.0482/0.0106/0.0041 (job `3217`) |
| 4 | Detection II: Nakagawa fine-tune & external eval | Done | Job `3218` fine-tune; Nakagawa test mAP50=0.9940/mAP50–95=0.8707; NomNaOCR-86 mAP50–95 0.6467→0.7826 (jobs `3219`/`3221`); labels-only handoff 2,953 pages / 467,276 boxes (job `3224`) |
| 5 | Recognition I: Expanded IDS & crop export | Done | CPU audit over 2,953 pages: 460,432 characters, 98.44% IDS coverage, 100% of ideographs, 7,205 OOV hits all markers/PUA; job `3234` proves the shipped dictionary is already CJKVI+YiBai merged (CJKVI wins 88,937/88,937; the merge adds 9 ExtG characters / 94 positions); job `3225` one-page detector (97 boxes); 97 crops + manifest; 5 zi.tools rows |
| 6 | Recognition II: LitBTTR logits inspection | Done | Job `3232`: checkpoint `fefcd077…` (79,784,922 B), vocab 469 (+PAD/SOS/EOS = 472); 97 boxes × 2 directions = 194 top-5 records; L2R first token is an operator on 76/97 boxes, R2L on 0/97 |
| 7 | Recognition III: Bidirectional decoding & ablation | Done | Jobs `3237`/`3243`/`3246`: all 8 lab fixtures exact; 467,276 boxes over 2,953 pages decoded in 36 min (215 boxes/s); candidates 80.22% unique / 10.53% ambiguous / 9.25% unmatched, 67.64% direction agreement; encoder-cached logits verified to 2.9e-6 against the documented runtime; bidirectional agrees with beam 42/50 vs 39 (l2r) and 38 (r2l) |

## Reproducing a week

Each Slurm script under `scripts/` is self-contained: it exports `LAB_WORKSPACE`,
`COURSE_REPOSITORY` and `ALT_REPO`, puts the course and project sources on `PYTHONPATH`, and
uses the shared course virtualenv. Submit with `sbatch scripts/<job>.sbatch`.

Verification commands:

```bash
cd /home/projectg4/alternativ
COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6 PYTHONPATH=src:$COURSE_REPOSITORY/src \
  /data/projectg4/project-ws2026-week6/.venv/bin/python -m pytest tests -q
```

## Deliberate omissions

Weeks 3–4 runs used `plots=False`. Week 5 exports one page of crops rather than the whole
467k-box handoff, because a full crop tree would consume the shared disk for no gain in
evidence; the exporter runs on any page tree and the omission is recorded in the Week 5 note.
The Week 4 handoff keeps its detector overlays (`predictions/week04-nomnaocr/images/`, 257 MB for 2,953 pages) because the lab data contract lists them beside the labels and manifest; they are rendered from the label tree by `scripts/week04_render_overlays.py` in a CPU job, not by rerunning the detector. Smaller demo runs such as `week05-one-page` keep labels only.

We also do not re-merge the IDS sources. The lecturer's `ids_exp.txt` is already the
CJKVI-authoritative + YiBai-fallback merge, and Week 5 forbids redoing it; `scripts/week05_merge_provenance.py`
records the evidence (88,937/88,937 shared characters agree with a CJKVI-only expansion, and the
merge contributes 9 Extension G characters across 94 corpus positions). The pinned CJKVI source
under `datasets/ids-sources/` exists only for that comparison and is never a recognizer input.
