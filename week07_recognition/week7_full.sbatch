#!/bin/bash
#SBATCH --job-name=g4-week7-full
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/data/projectg4/nom-ocr-project/runs/week7_recognition/full_v1/slurm-%j.log

set -euo pipefail

cd /data/projectg4/nom-ocr-project

export PYTHONUNBUFFERED=1

/data/projectg4/project-ws2026-week6/.venv/bin/python \
    week07_recognition/week7_pipeline.py \
    --batch-size 16 \
    --max-length 63
