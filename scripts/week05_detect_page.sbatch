#!/bin/bash
#SBATCH --job-name=w05-detect-page
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --output=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.out
#SBATCH --error=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.err
set -euo pipefail
export LAB_WORKSPACE=/data/projectg4/alternativ/lab-exercise
export ALT_REPO=/home/projectg4/alternativ
export PYTHONPATH="$ALT_REPO/src:/data/projectg4/project-ws2026-week6/src"
PY=/data/projectg4/project-ws2026-week6/.venv/bin/python
export YOLO_CONFIG_DIR="$LAB_WORKSPACE/.ultralytics"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
mkdir -p "$LAB_WORKSPACE/logs" "$YOLO_CONFIG_DIR" "$XDG_CACHE_HOME" "$LAB_WORKSPACE/predictions"
# Week 5 §5: one page, new run name so the Week 4 handoff stays untouched.
"$PY" "$ALT_REPO/scripts/week04_predict_labels.py" \
  --source-images /data/shared/project2026/nomnaocr/images \
  --page "DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a.jpg" \
  --model "$LAB_WORKSPACE/models/week04-nakagawa-ft/weights/best.pt" \
  --output-dir "$LAB_WORKSPACE/predictions/week05-one-page" \
  --imgsz 1280 --batch 1 --conf 0.25 --iou 0.5 --max-det 1000
