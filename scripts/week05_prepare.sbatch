#!/bin/bash
#SBATCH --job-name=w05-prepare
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.out
#SBATCH --error=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.err
# Week 5 CPU work: no GRES line, so this holds no GPU slice.
set -euo pipefail
export LAB_WORKSPACE=/data/projectg4/alternativ/lab-exercise
export COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6
export ALT_REPO=/home/projectg4/alternativ
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src"
PY="$COURSE_REPOSITORY/.venv/bin/python"
PAGE="DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a"
CROPS="$LAB_WORKSPACE/datasets/nomnaocr-recognition-crops/$PAGE"
mkdir -p "$LAB_WORKSPACE/metrics/week05-ids-coverage" "$ALT_REPO/reports/week05"

# 1. Corpus-wide IDS coverage and OOV locations (read-only corpus, ~30 s).
"$PY" "$ALT_REPO/scripts/week05_ids_audit.py" \
  --corpus-root /data/shared/project2026/nomnaocr \
  --ids-exp "$COURSE_REPOSITORY/nom-ids/ids_exp.txt" \
  --vocabulary "$COURSE_REPOSITORY/nom-ids/vocab_ids.txt" \
  --output "$LAB_WORKSPACE/metrics/week05-ids-coverage/coverage.json" \
  --summary "$ALT_REPO/reports/week05/ids_coverage_summary.md"

# 2. Crops for the selected page. The exporter refuses to clobber an existing
#    manifest, so this job owns the directory it regenerates.
rm -rf "$CROPS"
"$PY" "$ALT_REPO/scripts/week05_export_crops.py" \
  --page-image "/data/shared/project2026/nomnaocr/images/$PAGE.jpg" \
  --labels "$LAB_WORKSPACE/predictions/week05-one-page/labels/$PAGE.txt" \
  --source-root /data/shared/project2026/nomnaocr/images \
  --output-dir "$LAB_WORKSPACE/datasets/nomnaocr-recognition-crops" \
  --scale 1.2 \
  --contact-sheet "$ALT_REPO/reports/week05/contact_sheet-DVSKTT_thu_VI_10a.png"

echo "crops=$(find "$CROPS/crops" -name '*.png' | wc -l)"
sha256sum "$LAB_WORKSPACE/metrics/week05-ids-coverage/coverage.json"
