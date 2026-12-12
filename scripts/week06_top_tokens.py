"""Inspect next-token logits for one detector page (Week 6).

Builds contract crops for one page of the Week 4 handoff, runs the supplied
LitBTTR forward adapter under a left-to-right and a right-to-left prefix, and
writes a per-box top-token JSONL report plus the environment provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from PIL import Image

from nom_ocr_alt.ids import load_vocabulary
from nom_ocr_alt.recognition_inspect import (
    describe_environment,
    load_page_crops,
    render_character_crop,
    top_tokens_for,
    write_jsonl,
)
from nom_ocr_lab.recognition_runtime import RecognitionCrop, RecognizerRuntime, load_config


def _reference_crop(page_id: str, image: Image.Image) -> RecognitionCrop:
    return RecognitionCrop(
        page_id=page_id,
        box_id=0,
        image_path=Path("<rendered>"),
        class_id=0,
        confidence=None,
        normalized_box=(0.5, 0.5, 1.0, 1.0),
        pixel_box=(0, 0, image.width, image.height),
        expanded_box=(0, 0, image.width, image.height),
        image=image.convert("RGB"),
    )


def _summary(
    environment: dict,
    page,
    ltr: list[dict],
    rtl: list[dict],
    reference: list[dict],
    top_k: int,
) -> str:
    agree = 0
    compared = 0
    for left, right in zip(ltr, rtl):
        compared += 1
        agree += left["top"][0]["token_id"] == right["top"][0]["token_id"]
    lines = [
        "# Week 6 — next-token logits on one detector page",
        "",
        "## Configured recognizer",
        "",
        "| Setting | Value |",
        "| --- | --- |",
        f"| Checkpoint | `{environment['checkpoint']}` |",
        f"| Checkpoint bytes | {environment['checkpoint_bytes']:,} |",
        f"| Checkpoint SHA256 | `{environment['checkpoint_sha256']}` |",
        f"| Vocabulary | `{environment['vocabulary']}` ({environment['vocabulary_size']} tokens) |",
        f"| Checkpoint vocabulary (incl. PAD/SOS/EOS) | {environment['checkpoint_vocabulary_size']} |",
        f"| Special tokens | pad={environment['pad_idx']}, sos={environment['sos_idx']}, eos={environment['eos_idx']} |",
        f"| Preprocessing | {json.dumps(environment['preprocessing'], sort_keys=True)} |",
        f"| Device / batch | {environment['device']} / {environment['batch_size']} |",
        f"| Prefixes | ltr={environment['prefix_ltr']}, rtl={environment['prefix_rtl']} |",
        "",
        "## Page inspected",
        "",
        f"`{page.page_id}` — {page.image_size[0]}×{page.image_size[1]} px, "
        f"{len(page.crops)} detector boxes, labels `{page.label_path}`.",
        "",
        f"## First-token agreement between directions",
        "",
        f"Top-1 token identical for both prefixes on {agree}/{compared} boxes "
        f"({(agree / compared) if compared else 0:.1%}); the rest start from different "
        "ends of the IDS sequence.",
        "",
        f"## First {min(3, len(ltr))} boxes, top-{top_k} each way",
        "",
    ]
    for left, right in list(zip(ltr, rtl))[:3]:
        lines += [
            f"**box {left['box_id']}** (conf {left['confidence']})",
            "",
            "| direction | rank | token | token id | logit | probability |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
        for rank, (l_token, r_token) in enumerate(zip(left["top"], right["top"]), start=1):
            lines.append(
                f"| ltr | {rank} | {l_token['token']} | {l_token['token_id']} "
                f"| {l_token['logit']:.4f} | {l_token['probability']:.6f} |"
            )
            lines.append(
                f"| rtl | {rank} | {r_token['token']} | {r_token['token_id']} "
                f"| {r_token['logit']:.4f} | {r_token['probability']:.6f} |"
            )
        lines.append("")
    lines += [
        "## Reference crops",
        "",
        "| Reference | Input | Direction | Top-1 | Top-2 | Top-3 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in reference:
        top = record["top"]
        cells = " | ".join(f"{item['token']} ({item['probability']:.3f})" for item in top[:3])
        lines.append(
            f"| {record['reference']} | {record['input']} | {record['direction']} | {cells} |"
        )
    lines += [
        "",
        "No `greedy_search` or free-running decode is used here: every record comes from a "
        "single-token prefix, so these are teacher-forced next-token scores, not a transcription.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--page-image", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--fonts-dir", type=Path, required=True)
    parser.add_argument("--chinese-character", default="明")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    environment = describe_environment(config, vocabulary)
    page = load_page_crops(
        args.page_image.resolve(), args.labels.resolve(), args.source_root.resolve(), limit=args.limit
    )
    runtime = RecognizerRuntime(config)

    ltr = top_tokens_for(
        runtime, page.crops, vocabulary, prefix_id=config.sos_idx, direction="ltr", k=args.top_k
    )
    rtl = top_tokens_for(
        runtime, page.crops, vocabulary, prefix_id=config.eos_idx, direction="rtl", k=args.top_k
    )

    chinese_image = render_character_crop(args.chinese_character, args.fonts_dir / "NotoSansCJKjp-Regular.otf")
    nom_image = page.crops[0].image if page.crops else chinese_image
    reference_crops = [
        ("chinese", args.chinese_character, _reference_crop("reference-chinese", chinese_image)),
        ("nom-detector-crop", f"box {page.crops[0].box_id}" if page.crops else "none", _reference_crop("reference-nom", nom_image)),
    ]
    reference = []
    for kind, description, crop in reference_crops:
        for direction, prefix_id in (("ltr", config.sos_idx), ("rtl", config.eos_idx)):
            record = top_tokens_for(
                runtime, (crop,), vocabulary, prefix_id=prefix_id, direction=direction, k=args.top_k
            )[0]
            reference.append(
                {
                    "reference": kind,
                    "input": description,
                    "direction": direction,
                    "prefix": record["prefix"],
                    "top": record["top"],
                }
            )

    write_jsonl(args.output_jsonl, ltr + rtl)
    args.reference_json.parent.mkdir(parents=True, exist_ok=True)
    args.reference_json.write_text(
        json.dumps({"environment": environment, "references": reference}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(_summary(environment, page, ltr, rtl, reference, args.top_k), encoding="utf-8")

    print(f"page_id={page.page_id}")
    print(f"boxes={len(page.crops)}")
    print(f"records={len(ltr) + len(rtl)}")
    print(f"vocabulary_size={len(vocabulary)}")
    print(f"checkpoint_sha256={environment['checkpoint_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
