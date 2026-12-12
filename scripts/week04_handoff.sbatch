#!/bin/bash
#SBATCH --job-name=w04-handoff
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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
mkdir -p "$LAB_WORKSPACE/logs" "$YOLO_CONFIG_DIR" "$XDG_CACHE_HOME" "$LAB_WORKSPACE/predictions"
"$PY" "$ALT_REPO/scripts/week04_predict_labels.py" --source-images /data/shared/project2026/nomnaocr/images --model "$LAB_WORKSPACE/models/week04-nakagawa-ft/weights/best.pt" --output-dir "$LAB_WORKSPACE/predictions/week04-nomnaocr" --imgsz 1280 --batch 4 --conf 0.25 --iou 0.5 --max-det 1000
