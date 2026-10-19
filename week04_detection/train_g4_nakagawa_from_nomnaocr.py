"""Fine-tune the NomNaOCR-trained character detector on NakagawaLab."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "MIG-822aef03-bf94-5d72-bd27-dd86770c43e9"

from ultralytics import YOLO


def main() -> None:
    model = YOLO(
        "runs/g4_nomnaocr/from-week3-mthv2-1280/weights/best.pt"
    )

    model.train(
        data="runs/g4_week4_nakagawa_data/data.yaml",
        single_cls=True,
        device=0,
        workers=2,
        cache=False,
        imgsz=1280,
        batch=1,
        epochs=50,
        patience=10,
        optimizer="AdamW",
        lr0=0.0005,
        mosaic=0.0,
        max_det=500,
        plots=True,
        seed=0,
        deterministic=False,
        project="runs/g4_nakagawa_from_nomnaocr",
        name="best-1280",
        save=True,
        val=True,
    )


if __name__ == "__main__":
    main()
