#!/bin/bash
#SBATCH --job-name=w05-provenance
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# Week 5 CPU work: no GRES line, so this holds no GPU slice.
set -euo pipefail
: "${LAB_WORKSPACE:?Export LAB_WORKSPACE before submitting}"
: "${COURSE_REPOSITORY:?Export COURSE_REPOSITORY before submitting}"
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ALT_REPO="${ALT_REPO:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$ALT_REPO/src:$COURSE_REPOSITORY/src${PYTHONPATH:+:$PYTHONPATH}"
PY="$COURSE_REPOSITORY/.venv/bin/python"
CJKVI="$LAB_WORKSPACE/datasets/ids-sources/cjkvi-ids/ids.txt"
# The source dictionary is a dataset, so it lives under the lab workspace. It must
# stay byte-identical to the cjkvi/cjkvi-ids pin in the course converter.
EXPECTED=bfc70a8c09f9f5616ebf0543bd6681e67314e9f7ae2307e5ae8c6f15bdc5c6a6
echo "$EXPECTED  $CJKVI" | sha256sum -c -
mkdir -p "$LAB_WORKSPACE/metrics/week05-ids-provenance" "$ALT_REPO/reports/week05"

# The CJKVI-only expansion is a comparison baseline, never a recognizer input.
"$PY" "$ALT_REPO/scripts/week05_merge_provenance.py" \
  --corpus-root /data/shared/project2026/nomnaocr \
  --shipped-ids-exp "$COURSE_REPOSITORY/nom-ids/ids_exp.txt" \
  --cjkvi-ids "$CJKVI" \
  --output "$LAB_WORKSPACE/metrics/week05-ids-provenance/provenance.json" \
  --summary "$ALT_REPO/reports/week05/ids_provenance_summary.md"

sha256sum "$LAB_WORKSPACE/metrics/week05-ids-provenance/provenance.json"
