"""Week 1 helper: inspect and visualize the 5 durable NomNaOCR sample triplets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon, Rectangle
from PIL import Image

from nom_ocr_lab import discover_page_pairs, read_detection_annotations, read_line_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Week 1 NomNaOCR sample triplets.")
    parser.add_argument(
        "--sample-root",
        type=Path,
        default=None,
        help="Path to nomnaocr-sample directory (defaults to $LAB_WORKSPACE/datasets/nomnaocr-sample).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory to write overlay PNGs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_root = args.sample_root
    if sample_root is None:
        lab_ws = os.environ.get("LAB_WORKSPACE")
        if not lab_ws:
            raise RuntimeError("Pass --sample-root or set LAB_WORKSPACE.")
        sample_root = Path(lab_ws) / "datasets" / "nomnaocr-sample"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs = discover_page_pairs(sample_root)
    job_id = os.environ.get("SLURM_JOB_ID", "none")
    print(f"SLURM_JOB_ID={job_id} | sample_root={sample_root} | pairs={len(pairs)}")

    for idx, pair in enumerate(pairs, start=1):
        image = Image.open(pair.image_path).convert("RGB")
        lines = read_line_annotations(pair.label_path)
        dets = read_detection_annotations(pair.detection_label_path)
        total_chars = sum(len(a.text) for a in lines)
        print(
            f"Page {idx}: {pair.relative_image} | {image.width}x{image.height} | "
            f"lines={len(lines)} | text_chars={total_chars} | det_boxes={len(dets)} | "
            f"diff(boxes-chars)={len(dets) - total_chars:+d}"
        )
        for ln, a in enumerate(lines[:3], start=1):
            print(f"   L{ln}: {a.text}")

        fig, ax = plt.subplots(figsize=(10, 14))
        ax.imshow(image)
        for ln, a in enumerate(lines, start=1):
            ax.add_patch(Polygon(a.points, closed=True, fill=False, edgecolor="red", linewidth=1.5))
            ax.text(
                a.points[0][0],
                a.points[0][1],
                str(ln),
                color="yellow",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 1},
            )
        for d in dets:
            left = (d.x_center - d.width / 2) * image.width
            top = (d.y_center - d.height / 2) * image.height
            ax.add_patch(
                Rectangle(
                    (left, top),
                    d.width * image.width,
                    d.height * image.height,
                    fill=False,
                    edgecolor="cyan",
                    linewidth=0.8,
                )
            )
        ax.legend(
            handles=[
                Patch(facecolor="none", edgecolor="red", label="Line polygon + transcription"),
                Patch(facecolor="none", edgecolor="cyan", label="Character position only"),
            ],
            loc="upper right",
        )
        ax.set_title(f"{pair.image_path.name}: {len(lines)} lines ({total_chars} chars), {len(dets)} boxes")
        ax.axis("off")
        plt.tight_layout()
        out_png = args.out_dir / f"page_{idx}_{pair.image_path.stem}.png"
        fig.savefig(out_png, dpi=120)
        plt.close(fig)

    print(f"Saved {len(pairs)} overlay PNGs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
