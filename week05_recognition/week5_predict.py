from ultralytics import YOLO

model = YOLO(
    "/home/projectg4/workspace/nom-ocr-project/runs/detect/runs/g4_week4_nakagawa/from-mthv2-best-tmux-2/weights/best.pt"
)
model.predict(
    source="/home/projectg4/workspace/nom-ocr-project/nomnaocr_images.txt",
    imgsz=1280,
    conf=0.05,
    iou=0.7,
    max_det=500,
    device=0,
    save=False,
    save_txt=True,
    save_conf=True,
    project="/home/projectg4/workspace/nom-ocr-project/runs/g4_week5_recognition",
    name="detector_predictions_tmux2",
    verbose=False,
)
