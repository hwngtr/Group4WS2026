#!/bin/bash
#SBATCH --job-name=w06-inspect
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
export PYTHONPATH="$ALT_REPO/src:/data/projectg4/project-ws2026-week6/src"
PY=/data/projectg4/project-ws2026-week6/.venv/bin/python
export YOLO_CONFIG_DIR="$LAB_WORKSPACE/.ultralytics"
export XDG_CACHE_HOME="$LAB_WORKSPACE/.cache"
export NOM_ALT_CONFIG=/data/projectg4/alternativ/private_configs/recognition.yaml
export NOM_ALT_PAGE_DIR="$LAB_WORKSPACE/datasets/nomnaocr-recognition-crops/DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a"
export NOM_ALT_PAGE_IMAGE="/data/shared/project2026/nomnaocr/images/DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a.jpg"
export NOM_ALT_FONTS="$LAB_WORKSPACE/models/nom-ids/assets"
export NOM_ALT_JSONL="$LAB_WORKSPACE/predictions/week06-logits/DVSKTT_thu_VI_10a.top_tokens.jsonl"
mkdir -p "$LAB_WORKSPACE/logs" "$ALT_REPO/reports/week06" "$LAB_WORKSPACE/predictions/week06-logits"

# The report writer refuses to replace an existing report; clear this job's own
# outputs so a rerun regenerates them instead of failing on a stale file.
rm -f "$LAB_WORKSPACE/predictions/week06-logits/DVSKTT_thu_VI_10a.top_tokens.jsonl" \
      "$ALT_REPO/reports/week06/reference_inspections.json" \
      "$ALT_REPO/reports/week06/logits_summary.md"

# 1. Per-box top-token JSONL for the Week 5 detector page (both directions).
"$PY" "$ALT_REPO/scripts/week06_top_tokens.py" \
  --config "$NOM_ALT_CONFIG" \
  --page-image "$NOM_ALT_PAGE_IMAGE" \
  --labels "$LAB_WORKSPACE/predictions/week05-one-page/labels/DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a.txt" \
  --source-root /data/shared/project2026/nomnaocr/images \
  --output-jsonl "$LAB_WORKSPACE/predictions/week06-logits/DVSKTT_thu_VI_10a.top_tokens.jsonl" \
  --reference-json "$ALT_REPO/reports/week06/reference_inspections.json" \
  --summary "$ALT_REPO/reports/week06/logits_summary.md" \
  --fonts-dir "$NOM_ALT_FONTS" \
  --top-k 5

# 2. Execute the notebook in place so the committed copy carries real outputs.
cd "$ALT_REPO"
"$PY" -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=900 notebooks/week06_logits.ipynb
