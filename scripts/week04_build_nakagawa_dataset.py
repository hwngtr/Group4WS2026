from __future__ import annotations

"""Build the Week 4 single-class Nakagawa detection dataset from the shared source."""

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from nom_ocr_alt.detection import collapse_class_lines, nakagawa_relative_image

SPLITS = ("train", "val", "test")


def main() -> int:
    """Copy Nakagawa pages per the supplied manifests and collapse labels to class 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset-out", type=Path, required=True)
    parser.add_argument("--examples-out", type=Path, required=True)
    args = parser.parse_args()

    seen: dict[str, str] = {}
    split_rows: dict[str, list[dict]] = {}
    examples: dict[str, dict] = {}
    for split in SPLITS:
        manifest = args.source / f"{split}.txt"
        rows: list[dict] = []
        for raw in manifest.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            relative = nakagawa_relative_image(raw)
            if relative in seen:
                raise SystemExit(f"page {relative!r} appears in both {seen[relative]} and {split}")
            seen[relative] = split
            source_image = args.source / "images" / relative
            source_label = args.source / "labels" / Path(relative).with_suffix(".txt")
            if not source_image.is_file() or not source_label.is_file():
                raise SystemExit(f"missing pair for {relative!r}: {source_image} / {source_label}")
            lines = source_label.read_text(encoding="utf-8").splitlines()
            converted = collapse_class_lines(lines)
            dest_image = args.dataset_out / "images" / split / relative
            dest_label = args.dataset_out / "labels" / split / Path(relative).with_suffix(".txt")
            dest_image.parent.mkdir(parents=True, exist_ok=True)
            dest_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, dest_image)
            dest_label.write_text(
                "\n".join(converted) + ("\n" if converted else ""), encoding="utf-8"
            )
            rows.append(
                {
                    "image": relative,
                    "boxes": len(converted),
                    "first_before": next((line.strip() for line in lines if line.strip()), ""),
                    "first_after": converted[0] if converted else "",
                }
            )
            if split not in examples and rows[-1]["first_after"]:
                examples[split] = {
                    "image": relative,
                    "before": rows[-1]["first_before"],
                    "after": rows[-1]["first_after"],
                }
        split_rows[split] = rows

    args.dataset_out.mkdir(parents=True, exist_ok=True)
    (args.dataset_out / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {args.dataset_out.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "nc: 1",
                "names:",
                "  0: character",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_lines = [
        "# Nakagawa character-detection dataset (generated)",
        "",
        f"- Source: `{args.source.resolve()}` (read-only; manifests `train.txt`/`val.txt`/`test.txt` preserved as given, no reshuffling)",
        f"- Command: `{' '.join(sys.argv)}`",
        "- Conversion: first field of every label row rewritten to class `0`; normalized coordinates unchanged. "
        "The original first field is a character identity (13,078 distinct values in the source), not a detection class.",
        "",
        "| Split | Pages | Boxes |",
        "| --- | ---: | ---: |",
    ]
    for split in SPLITS:
        manifest_lines.append(
            f"| {split} | {len(split_rows[split])} | {sum(r['boxes'] for r in split_rows[split])} |"
        )
    (args.dataset_out / "manifest.md").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    args.examples_out.parent.mkdir(parents=True, exist_ok=True)
    args.examples_out.write_text(
        json.dumps(
            {
                "source": str(args.source.resolve()),
                "counts": {
                    split: {
                        "pages": len(split_rows[split]),
                        "boxes": sum(r["boxes"] for r in split_rows[split]),
                    }
                    for split in SPLITS
                },
                "examples": examples,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        " ".join(
            f"{split}={len(split_rows[split])}p/{sum(r['boxes'] for r in split_rows[split])}b"
            for split in SPLITS
        )
        + f" dataset_out={args.dataset_out.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
