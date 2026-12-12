#!/bin/bash
#SBATCH --job-name=w03-smoke
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:a100_2g.10gb_mps:1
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
test -f "$LAB_WORKSPACE/models/pretrained/yolo11n.pt"
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" train --data "$LAB_WORKSPACE/datasets/mth-practice/data.yaml" --model "$LAB_WORKSPACE/models/pretrained/yolo11n.pt" --name week03-practice-smoke --epochs 10 --imgsz 640 --batch 4 --patience 0
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" evaluate --data "$LAB_WORKSPACE/datasets/mth-practice/data.yaml" --model "$LAB_WORKSPACE/models/week03-practice-smoke/weights/best.pt" --split test --name week03-practice-smoke-test --imgsz 640 --batch 4
