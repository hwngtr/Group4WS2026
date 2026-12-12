"""Week 7 full pipeline: detector boxes -> crops -> bidirectional IDS decode.

Every page of the Week 4 prediction manifest is visited, including pages whose
detector found no boxes, so the output stays a complete account of the handoff.
Crops are decoded in batches through the configured recognizer, deduplicated per
page before the IDS -> Unicode lookup, and written as one JSONL record per box.

This script never assigns a character label to a box. Candidate characters are
lookups of the decoded IDS in the expanded dictionary, not ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary, reverse_ids
from nom_ocr_lab.recognition_runtime import RecognizerRuntime, load_config, preprocess

from nom_ocr_alt.crops import parse_yolo_rows
from nom_ocr_alt.decoding import (
    bidirectional_decode_batch,
    deduplicate_sequences,
    ids_candidates,
)
from nom_ocr_alt.decoding_runtime import EncoderCachedLogits, verify_against_runtime
from nom_ocr_alt.recognition_inspect import crop_from_row

_SPECIAL = {0: "<pad>", 1: "<sos>", 2: "<eos>"}


@dataclass(frozen=True)
class PageEntry:
    """One manifest page: relative image and label paths, kept together."""

    page_id: str
    image: str
    labels: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_strings(tokens: tuple[int, ...], vocabulary: list[str]) -> list[str]:
    """Map token ids to their vocabulary strings, naming the three specials.

    Args:
        tokens: Emitted token ids.
        vocabulary: Base token strings in checkpoint order (without specials).

    Returns:
        One string per token id.
    """
    named = []
    for token in tokens:
        if token in _SPECIAL:
            named.append(_SPECIAL[token])
        elif 0 <= token - 3 < len(vocabulary):
            named.append(vocabulary[token - 3])
        else:
            named.append(f"<unk:{token}>")
    return named


def page_entries(
    manifest: Path,
    labels_root: Path,
    images_root: Path,
    selected: set[str] | None,
) -> list[PageEntry]:
    """Build the page list from the detector manifest or, as a fallback, the label tree.

    Args:
        manifest: ``manifest.json`` written by the Week 4 handoff.
        labels_root: Root of the YOLO label tree.
        images_root: Root of the page images.
        selected: Optional page ids to keep.

    Returns:
        Pages in manifest order, filtered to ``selected`` when given.
    """
    entries: list[PageEntry] = []
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        for page in payload["pages"]:
            entries.append(PageEntry(page["page_id"], page["image"], page["labels"]))
    else:
        for label in sorted(labels_root.rglob("*.txt")):
            relative = label.relative_to(labels_root).with_suffix("")
            entries.append(
                PageEntry(relative.as_posix(), relative.as_posix() + ".jpg", label.relative_to(labels_root).as_posix())
            )
    if selected is not None:
        entries = [entry for entry in entries if entry.page_id in selected]
    for entry in entries:
        if not (images_root / entry.image).exists():
            raise FileNotFoundError(f"page image missing: {images_root / entry.image}")
        if not (labels_root / entry.labels).exists():
            raise FileNotFoundError(f"page labels missing: {labels_root / entry.labels}")
    return entries


@dataclass
class Accumulator:
    """Incremental counters over emitted records, so nothing large is held twice."""

    boxes: int = 0
    l2r_wins: int = 0
    r2l_wins: int = 0
    agreement: int = 0
    unmatched: int = 0
    ambiguous: int = 0
    unique_candidate: int = 0
    capped_l2r: int = 0
    capped_r2l: int = 0
    tokens_l2r: int = 0
    tokens_r2l: int = 0
    sequences: Counter = None
    ids: Counter = None

    def __post_init__(self) -> None:
        self.sequences = Counter()
        self.ids = Counter()

    def add(self, record: dict[str, object], max_length: int) -> None:
        """Fold one emitted record into the counters."""
        self.boxes += 1
        if record["direction"] == "l2r":
            self.l2r_wins += 1
        else:
            self.r2l_wins += 1
        if record["l2r"]["tokens"] == record["r2l"]["tokens"]:
            self.agreement += 1
        candidates = record["candidates"]
        if not candidates:
            self.unmatched += 1
        elif len(candidates) == 1:
            self.unique_candidate += 1
        else:
            self.ambiguous += 1
        length_l2r = len(record["l2r"]["tokens"])
        length_r2l = len(record["r2l"]["tokens"])
        self.tokens_l2r += length_l2r
        self.tokens_r2l += length_r2l
        if length_l2r >= max_length:
            self.capped_l2r += 1
        if length_r2l >= max_length:
            self.capped_r2l += 1
        self.sequences[tuple(record["chosen_tokens"])] += 1
        self.ids[record["ids"]] += 1


def decode_page(
    runtime: RecognizerRuntime,
    config,
    vocabulary: list[str],
    reverse: dict[str, tuple[str, ...]],
    image_path: Path,
    label_path: Path,
    images_root: Path,
    *,
    batch_size: int,
    alpha: float,
    max_length: int,
    step_logits=None,
    teacher_forced_logits=None,
    verify=None,
) -> list[dict[str, object]]:
    """Decode every detector box on one page into bidirectional IDS records.

    Args:
        runtime: Configured recognizer adapter.
        config: Loaded recognition configuration.
        vocabulary: Base token strings in checkpoint order.
        reverse: Expanded IDS to candidate characters.
        image_path: Page image.
        label_path: Matching YOLO label file.
        images_root: Root the page id is relative to.
        batch_size: Crops per forward pass.
        alpha: Length penalty exponent.
        max_length: Maximum decoding steps per direction.
        step_logits: Optional ``(crops, prefixes) -> [batch, vocabulary]`` override.
        teacher_forced_logits: Optional ``(crops, prefixes) -> [batch, step, vocabulary]`` override.
        verify: Optional callable run once on the first crop batch before decoding.

    Returns:
        One record per detector box, in box order.
    """
    import torch
    from PIL import Image

    step_logits = step_logits or runtime.next_token_logits
    teacher_forced_logits = teacher_forced_logits or runtime.teacher_forced_logits
    page_id = image_path.relative_to(images_root).with_suffix("").as_posix()
    rows = parse_yolo_rows(label_path.read_text(encoding="utf-8").splitlines())
    if not rows:
        return []
    device = str(config.inference.get("device", "cpu"))
    with Image.open(image_path) as handle:
        page = handle.convert("RGB")
    crops = [
        crop_from_row(page_id, image_path, page, row, float(config.preprocessing.get("expand_ratio", 1.2)))
        for row in rows
    ]
    decoded: list[tuple[object, dict[str, object]]] = []
    verified = False
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        tensor = torch.stack([preprocess(crop, config) for crop in batch]).to(device)
        if verify is not None and not verified:
            difference = verify(tensor)
            print(f"encoder-cache check: max |cached - runtime| = {difference:.3e}", flush=True)
            verified = True
        results = bidirectional_decode_batch(
            step_logits,
            teacher_forced_logits,
            tensor,
            sos_idx=config.sos_idx,
            eos_idx=config.eos_idx,
            max_length=max_length,
            pad_idx=int(config.model["pad_idx"]),
            alpha=alpha,
        )
        decoded.extend(zip(batch, results))
    # Deduplicate the winning token sequences before the dictionary lookup.
    unique, mapping = deduplicate_sequences(
        [result[result["best"]].tokens for _crop, result in decoded]
    )
    candidates = {
        sequence: ids_candidates("".join(token_strings(sequence, vocabulary)), reverse)
        for sequence in unique
    }
    records: list[dict[str, object]] = []
    for (crop, result), index in zip(decoded, mapping):
        named = {direction: token_strings(result[direction].tokens, vocabulary) for direction in ("l2r", "r2l")}
        records.append(
            {
                "page_id": crop.page_id,
                "box_id": crop.box_id,
                "class_id": crop.class_id,
                "confidence": crop.confidence,
                "normalized_box": list(crop.normalized_box),
                "pixel_box": list(crop.pixel_box),
                "expanded_box": list(crop.expanded_box),
                "direction": result["best"],
                "ids": "".join(named[result["best"]]),
                "candidates": list(candidates[unique[index]]),
                "l2r": {
                    "tokens": list(result["l2r"].tokens),
                    "ids": "".join(named["l2r"]),
                    "own": result["l2r"].own,
                    "cross": result["l2r"].cross,
                    "score": result["l2r"].score,
                },
                "r2l": {
                    "tokens": list(result["r2l"].tokens),
                    "ids": "".join(named["r2l"]),
                    "own": result["r2l"].own,
                    "cross": result["r2l"].cross,
                    "score": result["r2l"].score,
                },
                "chosen_tokens": list(result[result["best"]].tokens),
            }
        )
    return records


def write_summary(
    path_json: Path,
    path_md: Path,
    accumulator: Accumulator,
    pages: list[dict[str, object]],
    *,
    max_length: int,
    alpha: float,
    batch_size: int,
    elapsed: float,
    resources: dict[str, object],
    reverse: dict[str, tuple[str, ...]],
    output_jsonl: Path,
) -> dict[str, object]:
    """Aggregate and write the decoder-behaviour summary."""
    top = [
        {"ids": ids, "count": count, "candidates": list(ids_candidates(ids, reverse))}
        for ids, count in accumulator.ids.most_common(20)
    ]
    summary = {
        "kind": "week07-recognition",
        "version": 1,
        "resources": resources,
        "settings": {"max_length": max_length, "alpha": alpha, "batch_size": batch_size},
        "output_jsonl": output_jsonl.as_posix(),
        "output_jsonl_bytes": output_jsonl.stat().st_size,
        "pages_total": len(pages),
        "pages_with_boxes": sum(1 for page in pages if page["boxes"] > 0),
        "pages_without_boxes": [page["page_id"] for page in pages if page["boxes"] == 0],
        "boxes_total": accumulator.boxes,
        "direction_wins": {"l2r": accumulator.l2r_wins, "r2l": accumulator.r2l_wins},
        "direction_token_agreement": accumulator.agreement,
        "unique_winning_sequences": len(accumulator.sequences),
        "unique_decoded_ids": len(accumulator.ids),
        "unmatched": accumulator.unmatched,
        "ambiguous": accumulator.ambiguous,
        "unique_candidate": accumulator.unique_candidate,
        "max_length_capped": {"l2r": accumulator.capped_l2r, "r2l": accumulator.capped_r2l},
        "mean_tokens": {
            "l2r": accumulator.tokens_l2r / accumulator.boxes if accumulator.boxes else 0.0,
            "r2l": accumulator.tokens_r2l / accumulator.boxes if accumulator.boxes else 0.0,
        },
        "top_decoded_ids": top,
        "elapsed_seconds": elapsed,
        "boxes_per_second": accumulator.boxes / elapsed if elapsed > 0 else 0.0,
        "pages": pages,
    }
    path_json.parent.mkdir(parents=True, exist_ok=True)
    path_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Week 7 - bidirectional recognition",
        "",
        f"Output: `{output_jsonl}` ({summary['output_jsonl_bytes']:,} bytes)",
        "",
        "| Quantity | Value |",
        "| --- | --- |",
        f"| Pages | {summary['pages_total']:,} ({summary['pages_with_boxes']:,} with boxes, {len(summary['pages_without_boxes']):,} without) |",
        f"| Boxes decoded | {summary['boxes_total']:,} |",
        f"| Direction wins | l2r {accumulator.l2r_wins:,} / r2l {accumulator.r2l_wins:,} |",
        f"| Identical tokens both directions | {accumulator.agreement:,} |",
        f"| Unique winning sequences | {summary['unique_winning_sequences']:,} |",
        f"| Unique decoded IDS | {summary['unique_decoded_ids']:,} |",
        f"| Unmatched IDS (no Unicode candidate) | {accumulator.unmatched:,} |",
        f"| Ambiguous IDS (several candidates) | {accumulator.ambiguous:,} |",
        f"| Unique candidate | {accumulator.unique_candidate:,} |",
        f"| Max-length capped | l2r {accumulator.capped_l2r:,} / r2l {accumulator.capped_r2l:,} |",
        f"| Mean tokens | l2r {summary['mean_tokens']['l2r']:.2f} / r2l {summary['mean_tokens']['r2l']:.2f} |",
        f"| Elapsed | {elapsed:.1f} s ({summary['boxes_per_second']:.1f} boxes/s) |",
        "",
        "No character accuracy is claimed: detector crops have no character labels.",
        "",
    ]
    path_md.parent.mkdir(parents=True, exist_ok=True)
    path_md.write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--page", action="append", default=None)
    parser.add_argument("--limit-pages", type=int, default=None)
    parser.add_argument("--labels-root", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument(
        "--encoder-cache",
        action="store_true",
        help="Encode each crop batch once and step only the decoder (verified against the runtime).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    expanded = load_expanded_ids(config.paths["expanded_ids"])
    reverse = reverse_ids(expanded)
    images_root = args.images_root or config.paths["images"]
    labels_root = args.labels_root or config.paths["detector_labels"]
    manifest = args.manifest or (labels_root.parent / "manifest.json")
    entries = page_entries(manifest, labels_root, images_root, set(args.page) if args.page else None)
    if args.limit_pages is not None:
        entries = entries[: args.limit_pages]
    max_length = args.max_length or int(config.inference.get("max_length", 63))
    batch_size = args.batch_size or int(config.inference.get("batch_size", 32))
    if args.output_jsonl.exists() and args.output_jsonl.stat().st_size > 0:
        raise FileExistsError(f"refusing to overwrite existing report: {args.output_jsonl}")

    runtime = RecognizerRuntime(config)
    step_logits = None
    teacher_forced_logits = None
    verify = None
    if args.encoder_cache:
        import torch

        cached = EncoderCachedLogits(runtime)
        step_logits = cached.next_token_logits
        teacher_forced_logits = cached.teacher_forced_logits

        def verify(tensor):
            checks = [
                (tensor[:2], torch.tensor([[config.sos_idx], [config.eos_idx]], device=tensor.device)),
                (tensor[:1], torch.tensor([[config.sos_idx, 5, 7]], device=tensor.device)),
            ]
            return max(
                verify_against_runtime(cached, runtime, crops, prefixes) for crops, prefixes in checks
            )
    resources = {
        "recognizer_checkpoint": config.paths["recognizer_checkpoint"].as_posix(),
        "checkpoint_sha256": _sha256(config.paths["recognizer_checkpoint"]),
        "vocabulary": config.paths["vocabulary"].as_posix(),
        "vocabulary_sha256": _sha256(config.paths["vocabulary"]),
        "expanded_ids": config.paths["expanded_ids"].as_posix(),
        "expanded_ids_sha256": _sha256(config.paths["expanded_ids"]),
        "expanded_entries": len(expanded),
        "detector_labels": labels_root.as_posix(),
        "images": images_root.as_posix(),
        "manifest": manifest.as_posix() if manifest.exists() else None,
        "config": args.config.as_posix(),
    }

    started = time.monotonic()
    pages: list[dict[str, object]] = []
    accumulator = Accumulator()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as sink:
        for index, entry in enumerate(entries, start=1):
            records = decode_page(
                runtime,
                config,
                vocabulary,
                reverse,
                images_root / entry.image,
                labels_root / entry.labels,
                images_root,
                batch_size=batch_size,
                alpha=args.alpha,
                max_length=max_length,
                step_logits=step_logits,
                teacher_forced_logits=teacher_forced_logits,
                verify=verify,
            )
            for record in records:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                accumulator.add(record, max_length)
            pages.append({"page_id": entry.page_id, "boxes": len(records)})
            if index % 25 == 0:
                rate = accumulator.boxes / max(time.monotonic() - started, 1e-9)
                print(f"pages={index}/{len(entries)} boxes={accumulator.boxes} boxes_per_second={rate:.1f}", flush=True)
    elapsed = time.monotonic() - started
    line_count = sum(1 for _ in args.output_jsonl.open(encoding="utf-8"))
    if line_count != accumulator.boxes:
        raise RuntimeError(f"JSONL has {line_count} lines but {accumulator.boxes} records were counted")
    summary = write_summary(
        args.summary_json,
        args.summary_md,
        accumulator,
        pages,
        max_length=max_length,
        alpha=args.alpha,
        batch_size=batch_size,
        elapsed=elapsed,
        resources=resources,
        reverse=reverse,
        output_jsonl=args.output_jsonl,
    )
    print(
        f"pages={summary['pages_total']} boxes={summary['boxes_total']} "
        f"elapsed={summary['elapsed_seconds']:.1f}s rate={summary['boxes_per_second']:.1f}/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
