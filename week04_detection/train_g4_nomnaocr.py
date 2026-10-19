import os
from pathlib import Path

# Dùng MIG 2g.10gb đã chọn trước đó
os.environ["CUDA_VISIBLE_DEVICES"] = (
    "MIG-822aef03-bf94-5d72-bd27-dd86770c43e9"
)

from ultralytics import YOLO

ROOT = Path("/data/projectg4/nom-ocr-project")

# Week 3: model đã train trên MTHv2
MODEL_PATH = (
    ROOT
    / "runs/detect/runs/g4_week3_mthv2/"
      "full-1280-mig2/weights/best.pt"
)

# Dataset NomNaOCR đã chuẩn bị
DATA_PATH = ROOT / "runs/g4_nomnaocr_prepared/data.yaml"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Không tìm thấy dataset config: {DATA_PATH}")

model = YOLO(str(MODEL_PATH))

results = model.train(
    data=str(DATA_PATH),
    epochs=30,
    imgsz=1280,
    batch=1,
    patience=8,
    optimizer="AdamW",
    lr0=0.0005,
    device=0,
    workers=4,
    seed=42,
    deterministic=True,
    val=True,
    save=True,
    plots=True,
    project=str(ROOT / "runs/g4_nomnaocr"),
    name="from-week3-mthv2-1280",
    exist_ok=False,
)

print("NomNaOCR fine-tuning completed.")
print(f"Results saved under: {results.save_dir}")