#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="MIG-822aef03-bf94-5d72-bd27-dd86770c43e9"
export PYTHONUNBUFFERED=1

mkdir -p logs
log_file="logs/g4_week4_nakagawa_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$log_file") 2>&1

echo "Start time: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Log: $log_file"

python - <<'PY'
import torch

device_name = torch.cuda.get_device_name(0)
free, total = torch.cuda.mem_get_info(0)
print(f"Device: {device_name}")
print(f"Memory before training: {free / 1024**3:.2f} GiB free / {total / 1024**3:.2f} GiB")
if free < 4 * 1024**3:
    raise SystemExit("Less than 4 GiB is free on the assigned MIG slice; stopping before training.")
PY

set +e
python -u week04_detection/train_g4_week4_nakagawa.py
status=$?
set -e
echo "Training process exit code: $status"
echo "End time: $(date --iso-8601=seconds)"
exit "$status"
