#!/bin/bash
#SBATCH --job-name=w03-eval
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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
mkdir -p "$LAB_WORKSPACE/logs" "$YOLO_CONFIG_DIR" "$XDG_CACHE_HOME" "$LAB_WORKSPACE/models" "$LAB_WORKSPACE/metrics"
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" evaluate --data /data/shared/project2026/mth-full-project-ws2026/data.yaml --model "$LAB_WORKSPACE/models/pretrained/yolo11n.pt" --split test --name week03-mth1000-coco --imgsz 1280 --batch 4
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" evaluate --data /data/shared/project2026/mth-full-project-ws2026/data.yaml --model "$LAB_WORKSPACE/models/week03-mth1200-full/weights/best.pt" --split test --name week03-mth1000-trained --imgsz 1280 --batch 4
