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
# CPU-only work: no GRES line, so this holds no GPU slice.
set -euo pipefail
: "${LAB_WORKSPACE:?Export LAB_WORKSPACE before submitting}"
: "${COURSE_REPOSITORY:?Export COURSE_REPOSITORY before submitting}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ALT_REPO="${ALT_REPO:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$COURSE_REPOSITORY/.venv/bin/python"
HANDOFF="$LAB_WORKSPACE/predictions/week04-nomnaocr"

"$PY" "$ALT_REPO/scripts/week04_render_overlays.py" \
  --manifest "$HANDOFF/manifest.json" \
  --images-root /data/shared/project2026/nomnaocr/images \
  --labels-root "$HANDOFF/labels" \
  --output-images "$HANDOFF/images"

find "$HANDOFF/images" -name '*.jpg' | wc -l
du -sh "$HANDOFF/images"
