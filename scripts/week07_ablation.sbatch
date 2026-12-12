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
set -euo pipefail
: "${LAB_WORKSPACE:?Export LAB_WORKSPACE before submitting}"
: "${COURSE_REPOSITORY:?Export COURSE_REPOSITORY before submitting}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ALT_REPO="${ALT_REPO:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$COURSE_REPOSITORY/.venv/bin/python"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
mkdir -p "$ALT_REPO/reports/week07"

rm -f "$ALT_REPO/reports/week07/ablation.json" "$ALT_REPO/reports/week07/ablation.md"

"$PY" "$ALT_REPO/scripts/week07_ablation.py" \
  --config "${RECOGNITION_CONFIG:-$LAB_WORKSPACE/../private_configs/recognition.yaml}" \
  --labels-root "$LAB_WORKSPACE/predictions/week05-one-page/labels" \
  --images-root /data/shared/project2026/nomnaocr/images \
  --page "DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a" \
  --batch-size 128 \
  --beam-limit 50 \
  --output-json "$ALT_REPO/reports/week07/ablation.json" \
  --output-md "$ALT_REPO/reports/week07/ablation.md"
