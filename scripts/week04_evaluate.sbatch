#!/bin/bash
#SBATCH --job-name=w04-eval
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:a100_2g.10gb:1
set -euo pipefail
: "${LAB_WORKSPACE:?Export LAB_WORKSPACE before submitting}"
: "${COURSE_REPOSITORY:?Export COURSE_REPOSITORY before submitting}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ALT_REPO="${ALT_REPO:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$COURSE_REPOSITORY/.venv/bin/python"
export YOLO_CONFIG_DIR="$LAB_WORKSPACE/.ultralytics"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
mkdir -p "$LAB_WORKSPACE/logs" "$YOLO_CONFIG_DIR" "$XDG_CACHE_HOME" "$LAB_WORKSPACE/models" "$LAB_WORKSPACE/metrics"
RUN="$ALT_REPO/scripts/week03_run_detector.py"
"$PY" "$RUN" evaluate --data "$LAB_WORKSPACE/datasets/nakagawa-character-detection/data.yaml" --model "$LAB_WORKSPACE/models/week04-nakagawa-ft/weights/best.pt" --split test --name week04-nakagawa-test --imgsz 1280 --batch 4
"$PY" "$RUN" evaluate --data "$LAB_WORKSPACE/datasets/nomnaocr-character-detection/data.yaml" --model "$LAB_WORKSPACE/models/week03-mth1200-full/weights/best.pt" --split test --name week04-nomnaocr-week3 --imgsz 1280 --batch 4
"$PY" "$RUN" evaluate --data "$LAB_WORKSPACE/datasets/nomnaocr-character-detection/data.yaml" --model "$LAB_WORKSPACE/models/week04-nakagawa-ft/weights/best.pt" --split test --name week04-nomnaocr-week4 --imgsz 1280 --batch 4
