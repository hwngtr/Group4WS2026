#!/bin/bash
#SBATCH --job-name=w07-one-page
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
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
BATCH="${W07_BATCH:-32}"
SUFFIX="${W07_SUFFIX:-}"
EXTRA=()
if [ "${W07_CACHE:-0}" = "1" ]; then EXTRA+=(--encoder-cache); fi
mkdir -p "$LAB_WORKSPACE/predictions/week07-recognition" "$ALT_REPO/reports/week07"

# The report writers refuse to replace existing outputs; clear this job's own.
rm -f "$LAB_WORKSPACE/predictions/week07-recognition/one-page${SUFFIX}.jsonl" \
      "$ALT_REPO/reports/week07/one_page_summary${SUFFIX}.json" \
      "$ALT_REPO/reports/week07/one_page_summary${SUFFIX}.md"

"$PY" "$ALT_REPO/scripts/week07_decode.py" \
  --config /data/projectg4/alternativ/private_configs/recognition.yaml \
  --page "DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a" \
  --labels-root "$LAB_WORKSPACE/predictions/week05-one-page/labels" \
  --images-root /data/shared/project2026/nomnaocr/images \
  --batch-size "$BATCH" \
  "${EXTRA[@]+"${EXTRA[@]}"}" \
  --output-jsonl "$LAB_WORKSPACE/predictions/week07-recognition/one-page${SUFFIX}.jsonl" \
  --summary-json "$ALT_REPO/reports/week07/one_page_summary${SUFFIX}.json" \
  --summary-md "$ALT_REPO/reports/week07/one_page_summary${SUFFIX}.md"
