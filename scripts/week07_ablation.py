"""Week 7 ablation: is the second direction worth it?

Decodes the same detector crops three ways (left-to-right only, right-to-left
only, bidirectional) and, for a bounded sample, compares all three against the
checkpoint's beam search as a stronger reference. Reports decoder agreement and
how often each direction wins, never character accuracy: these crops have no
character labels.

Run it on a GPU allocation. Beam search is one image at a time and is therefore
capped by ``--beam-limit``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary, reverse_ids
from nom_ocr_lab.recognition_runtime import RecognizerRuntime, load_config, preprocess

from nom_ocr_alt.crops import parse_yolo_rows
from nom_ocr_alt.decoding import (
    bidirectional_decode_batch,
    decode_direction_batch,
    ids_candidates,
)
from nom_ocr_alt.decoding_runtime import EncoderCachedLogits
from nom_ocr_alt.recognition_inspect import crop_from_row


def _ids(tokens: tuple[int, ...], vocabulary: list[str]) -> str:
    special = {0: "<pad>", 1: "<sos>", 2: "<eos>"}
    named = []
    for token in tokens:
        if token in special:
            named.append(special[token])
        elif 0 <= token - 3 < len(vocabulary):
            named.append(vocabulary[token - 3])
        else:
            named.append(f"<unk:{token}>")
    return "".join(named)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--page", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--beam-limit", type=int, default=100)
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    import torch

    config = load_config(args.config)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    reverse = reverse_ids(load_expanded_ids(config.paths["expanded_ids"]))
    runtime = RecognizerRuntime(config)
    cached = EncoderCachedLogits(runtime)
    device = str(config.inference.get("device", "cpu"))
    max_length = int(config.inference.get("max_length", 63))
    page_image = args.images_root / f"{args.page}.jpg"
    label_path = args.labels_root / f"{args.page}.txt"
    rows = parse_yolo_rows(label_path.read_text(encoding="utf-8").splitlines())
    from PIL import Image

    with Image.open(page_image) as handle:
        page = handle.convert("RGB")
    crops = [
        crop_from_row(args.page, page_image, page, row, float(config.preprocessing.get("expand_ratio", 1.2)))
        for row in rows
    ]

    hypotheses: dict[str, list[tuple[int, ...]]] = {"l2r": [], "r2l": [], "bidirectional": []}
    started = time.monotonic()
    for start in range(0, len(crops), args.batch_size):
        batch = crops[start : start + args.batch_size]
        tensor = torch.stack([preprocess(crop, config) for crop in batch]).to(device)
        for direction in ("l2r", "r2l"):
            tokens, _own = decode_direction_batch(
                cached.next_token_logits,
                tensor,
                direction=direction,
                sos_idx=config.sos_idx,
                eos_idx=config.eos_idx,
                max_length=max_length,
                pad_idx=int(config.model["pad_idx"]),
            )
            hypotheses[direction].extend(tokens)
        combined = bidirectional_decode_batch(
            cached.next_token_logits,
            cached.teacher_forced_logits,
            tensor,
            sos_idx=config.sos_idx,
            eos_idx=config.eos_idx,
            max_length=max_length,
            pad_idx=int(config.model["pad_idx"]),
            alpha=1.0,
        )
        hypotheses["bidirectional"].extend(result[result["best"]].tokens for result in combined)
    decode_seconds = time.monotonic() - started

    beam: list[tuple[int, ...] | None] = []
    beam_started = time.monotonic()
    for crop in crops[: args.beam_limit]:
        tensor = preprocess(crop, config).to(device)
        beam.append(tuple(runtime.backend.model.beam_search(tensor, beam_size=args.beam_size)))
    beam_seconds = time.monotonic() - beam_started

    names = ["l2r", "r2l", "bidirectional"]
    agreement = {
        "~".join(sorted((left, right))): sum(
            1 for a, b in zip(hypotheses[left], hypotheses[right]) if a == b
        )
        for left in names
        for right in names
        if left < right
    }
    direction_disagreement = sum(
        1 for a, b in zip(hypotheses["l2r"], hypotheses["r2l"]) if a != b
    )
    # Which direction does the bidirectional decoder keep when the two disagree?
    bidirectional_choices = Counter()
    for index, (a, b) in enumerate(zip(hypotheses["l2r"], hypotheses["r2l"])):
        if a != b:
            chosen = hypotheses["bidirectional"][index]
            bidirectional_choices["l2r" if chosen == a else "r2l" if chosen == b else "neither"] += 1
    beam_agreement = {
        name: sum(1 for a, b in zip(hypotheses[name][: len(beam)], beam) if b is not None and a == b)
        for name in names
    }
    unmatched = {
        name: sum(1 for tokens in hypotheses[name] if not ids_candidates(_ids(tokens, vocabulary), reverse))
        for name in names
    }
    payload = {
        "kind": "week07-ablation",
        "version": 1,
        "page": args.page,
        "boxes": len(crops),
        "settings": {
            "batch_size": args.batch_size,
            "max_length": max_length,
            "beam_limit": args.beam_limit,
            "beam_size": args.beam_size,
        },
        "agreement": agreement,
        "direction_disagreement": direction_disagreement,
        "bidirectional_choice_when_directions_differ": dict(bidirectional_choices),
        "beam_sample": len(beam),
        "beam_agreement": beam_agreement,
        "unmatched": unmatched,
        "mean_tokens": {
            name: (sum(len(tokens) for tokens in values) / len(values) if values else 0.0)
            for name, values in hypotheses.items()
        },
        "decode_seconds": decode_seconds,
        "beam_seconds": beam_seconds,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Week 7 ablation - is the second direction worth it?",
        "",
        f"Page: `{args.page}`, {len(crops):,} detector boxes, max length {max_length}.",
        "",
        "| Quantity | Value |",
        "| --- | --- |",
        f"| l2r vs r2l token agreement | {agreement['l2r~r2l']:,} / {len(crops):,} |",
        f"| l2r vs bidirectional | {agreement['bidirectional~l2r']:,} |",
        f"| r2l vs bidirectional | {agreement['bidirectional~r2l']:,} |",
        f"| Directions disagree | {direction_disagreement:,} |",
        f"| Bidirectional keeps on disagreement | {dict(bidirectional_choices)} |",
        f"| Beam agreement (first {len(beam)} boxes) | " + ", ".join(f"{name} {count}" for name, count in beam_agreement.items()) + " |",
        f"| Unmatched IDS | " + ", ".join(f"{name} {count}" for name, count in unmatched.items()) + " |",
        f"| Mean tokens | " + ", ".join(f"{name} {value:.2f}" for name, value in payload["mean_tokens"].items()) + " |",
        f"| Decode time | {decode_seconds:.1f} s |",
        f"| Beam time | {beam_seconds:.1f} s for {len(beam)} boxes |",
        "",
        "No character accuracy is claimed: the crops have no character labels, so these are decoder-behaviour comparisons only.",
        "",
    ]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"boxes={len(crops)} l2r~r2l={agreement['l2r~r2l']} "
        f"beam_agreement={beam_agreement} decode={decode_seconds:.1f}s beam={beam_seconds:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
