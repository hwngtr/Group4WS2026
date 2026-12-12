#!/bin/bash
#SBATCH --job-name=w07-ablation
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
export COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6
export ALT_REPO=/home/projectg4/alternativ
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src"
PY="$COURSE_REPOSITORY/.venv/bin/python"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
mkdir -p "$ALT_REPO/reports/week07"

rm -f "$ALT_REPO/reports/week07/ablation.json" "$ALT_REPO/reports/week07/ablation.md"

"$PY" "$ALT_REPO/scripts/week07_ablation.py" \
  --config /data/projectg4/alternativ/private_configs/recognition.yaml \
  --labels-root "$LAB_WORKSPACE/predictions/week05-one-page/labels" \
  --images-root /data/shared/project2026/nomnaocr/images \
  --page "DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a" \
  --batch-size 128 \
  --beam-limit 50 \
  --output-json "$ALT_REPO/reports/week07/ablation.json" \
  --output-md "$ALT_REPO/reports/week07/ablation.md"
