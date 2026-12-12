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
test -f "$LAB_WORKSPACE/models/pretrained/yolo11n.pt"
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" train --data "$LAB_WORKSPACE/datasets/mth-practice/data.yaml" --model "$LAB_WORKSPACE/models/pretrained/yolo11n.pt" --name week03-practice-smoke --epochs 10 --imgsz 640 --batch 4 --patience 0
"$PY" "$ALT_REPO/scripts/week03_run_detector.py" evaluate --data "$LAB_WORKSPACE/datasets/mth-practice/data.yaml" --model "$LAB_WORKSPACE/models/week03-practice-smoke/weights/best.pt" --split test --name week03-practice-smoke-test --imgsz 640 --batch 4
