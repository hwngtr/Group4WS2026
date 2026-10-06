import os
import argparse

os.environ["CUDA_VISIBLE_DEVICES"] = "MIG-822aef03-bf94-5d72-bd27-dd86770c43e9"

from ultralytics import YOLO


DATA = "runs/g4_week3_mthv2_data/data.yaml"

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="run a short data-pipeline check")
args = parser.parse_args()

model = YOLO("yolo11n.pt")
common = {
    "data": DATA,
    "single_cls": True,
    "device": 0,
    "workers": 2,
    "cache": False,
    "project": "runs/g4_week3_mthv2",
    "save": True,
}

if args.smoke:
    model.train(
        **common,
        epochs=1,
        fraction=0.02,
        val=False,
        imgsz=640,
        batch=1,
        name="smoke-test",
    )
else:
    model.train(
        **common,
        epochs=100,
        imgsz=1280,
        batch=1,
        patience=5,
        mosaic=0.0,
        pretrained=True,
        plots=True,
        seed=0,
        deterministic=False,
        name="full-1280-mig2",
    )
