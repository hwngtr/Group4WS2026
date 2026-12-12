#!/bin/bash
#SBATCH --job-name=w07-full
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a100_2g.10gb:1
set -euo pipefail
: "${LAB_WORKSPACE:?Export LAB_WORKSPACE before submitting}"
: "${COURSE_REPOSITORY:?Export COURSE_REPOSITORY before submitting}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ALT_REPO="${ALT_REPO:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$COURSE_REPOSITORY/.venv/bin/python"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
mkdir -p "$LAB_WORKSPACE/predictions/week07-recognition" "$ALT_REPO/reports/week07"

# The report writers refuse to replace existing outputs; clear this job's own.
rm -f "$LAB_WORKSPACE/predictions/week07-recognition/full.jsonl" \
      "$ALT_REPO/reports/week07/full_summary.json" \
      "$ALT_REPO/reports/week07/full_summary.md"

# The whole Week 4 handoff: 2,953 pages, including pages with no boxes.
"$PY" "$ALT_REPO/scripts/week07_decode.py" \
  --config "${RECOGNITION_CONFIG:-$LAB_WORKSPACE/../private_configs/recognition.yaml}" \
  --batch-size 256 \
  --encoder-cache \
  --output-jsonl "$LAB_WORKSPACE/predictions/week07-recognition/full.jsonl" \
  --summary-json "$ALT_REPO/reports/week07/full_summary.json" \
  --summary-md "$ALT_REPO/reports/week07/full_summary.md"
