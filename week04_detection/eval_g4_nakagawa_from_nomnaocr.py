import os

os.environ["CUDA_VISIBLE_DEVICES"] = "MIG-822aef03-bf94-5d72-bd27-dd86770c43e9"

from ultralytics import YOLO


def main():
    model = YOLO(
        "runs/detect/runs/g4_nakagawa_from_nomnaocr/best-1280/weights/best.pt"
    )

    metrics = model.val(
        data="runs/g4_week4_nakagawa_data/data.yaml",
        split="test",
        imgsz=1280,
        batch=1,
        device=0,
        workers=2,
        max_det=500,
        plots=True,
        project="/data/projectg4/nom-ocr-project/evaluations/nakagawa_from_nomnaocr",
        name="test-best-1280",
    )

    print("\n===== NAKAGAWA TEST RESULTS =====")
    for key, value in metrics.results_dict.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
