from __future__ import annotations

"""Detect characters on NomNaOCR pages and write labels only (no annotated images)."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def main() -> int:
    """Write one YOLO label file (with confidence) per source page, plus a manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-images", type=Path, required=True)
    parser.add_argument(
        "--page",
        action="append",
        default=None,
        help="Page path relative to --source-images, repeatable; defaults to every page below the root",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=1000)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.rglob("*")):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {args.output_dir}")
    source_root = args.source_images.resolve()
    if args.page:
        images = [source_root / relative for relative in args.page]
        missing = [path for path in images if not path.is_file()]
        if missing:
            raise SystemExit(f"requested pages are missing: {missing}")
    else:
        images = sorted(
            path for path in source_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not images:
        raise SystemExit(f"no supported images found below {source_root}")

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    pages = []
    total_boxes = 0
    for start in range(0, len(images), args.batch):
        chunk = images[start : start + args.batch]
        results = model.predict(
            source=[str(path) for path in chunk],
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            save=False,
            save_txt=False,
            single_cls=True,
            stream=True,
            verbose=False,
        )
        for result in results:
            relative = Path(result.path).absolute().relative_to(source_root)
            label_path = args.output_dir / "labels" / relative.with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            result.save_txt(str(label_path), save_conf=True)
            label_path.touch(exist_ok=True)
            total_boxes += len(result.boxes)
            pages.append(
                {
                    "page_id": relative.with_suffix("").as_posix(),
                    "image": relative.as_posix(),
                    "labels": relative.with_suffix(".txt").as_posix(),
                }
            )
    manifest = {
        "version": 1,
        "kind": "detector-predictions",
        "source_images": str(source_root),
        "model": str(args.model.resolve()),
        "settings": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "confidence": args.conf,
            "nms_iou": args.iou,
            "max_det": args.max_det,
            "single_cls": True,
        },
        "pages": pages,
        "total_boxes": total_boxes,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"pages={len(pages)} boxes={total_boxes} output_dir={args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
