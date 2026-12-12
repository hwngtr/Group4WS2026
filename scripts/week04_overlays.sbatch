#!/bin/bash
#SBATCH --job-name=w04-overlays
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.out
#SBATCH --error=/data/projectg4/alternativ/lab-exercise/logs/%x-%j.err
# CPU-only work: no GRES line, so this holds no GPU slice.
set -euo pipefail
export LAB_WORKSPACE=/data/projectg4/alternativ/lab-exercise
export COURSE_REPOSITORY=/data/projectg4/project-ws2026-week6
export ALT_REPO=/home/projectg4/alternativ
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src"
PY="$COURSE_REPOSITORY/.venv/bin/python"
HANDOFF="$LAB_WORKSPACE/predictions/week04-nomnaocr"

"$PY" "$ALT_REPO/scripts/week04_render_overlays.py" \
  --manifest "$HANDOFF/manifest.json" \
  --images-root /data/shared/project2026/nomnaocr/images \
  --labels-root "$HANDOFF/labels" \
  --output-images "$HANDOFF/images"

find "$HANDOFF/images" -name '*.jpg' | wc -l
du -sh "$HANDOFF/images"
