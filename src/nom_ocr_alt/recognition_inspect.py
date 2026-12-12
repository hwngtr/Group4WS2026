"""Crop iteration and next-token inspection around the supplied LitBTTR adapter.

The model access itself stays in :mod:`nom_ocr_lab.recognition_runtime`; this
module only builds contract crops, batches prefixes, and turns logits into
top-*k* records so Week 6 can inspect the recognizer without writing a decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nom_ocr_lab.recognition_runtime import (
    RecognitionConfig,
    RecognitionCrop,
    RecognizerRuntime,
    preprocess,
)

from .crops import expanded_square_crop, normalized_to_pixel, parse_yolo_rows

__all__ = [
    "PageCrops",
    "crop_from_row",
    "describe_environment",
    "load_page_crops",
    "render_character_crop",
    "top_tokens_for",
    "write_jsonl",
]


@dataclass(frozen=True)
class PageCrops:
    """Every detector box on one page expressed as recognizer crops."""

    page_id: str
    image_path: Path
    label_path: Path
    image_size: tuple[int, int]
    crops: tuple[RecognitionCrop, ...]


def crop_from_row(
    page_id: str,
    image_path: Path,
    page: Image.Image,
    row,
    scale: float = 1.2,
) -> RecognitionCrop:
    """Build one recognizer crop from a detector row.

    Args:
        page_id: Relative page path without its suffix.
        image_path: Source page image.
        page: Decoded RGB page.
        row: Parsed detector row from the label file.
        scale: Nominal square expansion factor.

    Returns:
        A crop carrying both box coordinate systems and the decoded pixels.
    """
    pixel_box = normalized_to_pixel(row.normalized_box, page.width, page.height)
    box = expanded_square_crop(pixel_box, page.width, page.height, scale=scale)
    return RecognitionCrop(
        page_id=page_id,
        box_id=row.box_id,
        image_path=image_path,
        class_id=row.class_id,
        confidence=row.confidence,
        normalized_box=row.normalized_box,
        pixel_box=box.pixel_box,
        expanded_box=box.expanded_box,
        image=page.crop(box.expanded_box),
    )


def load_page_crops(
    page_image: Path,
    label_path: Path,
    source_root: Path,
    *,
    limit: int | None = None,
    scale: float = 1.2,
) -> PageCrops:
    """Read a page, parse its detector rows, and build crops for each row.

    Args:
        page_image: Absolute page image path.
        label_path: Matching YOLO label file.
        source_root: Root the page path is made relative to for ``page_id``.
        limit: Keep only the first ``limit`` rows, for a bounded inspection run.
        scale: Nominal square expansion factor.

    Returns:
        The page id, source paths, page size, and crops in detector-row order.
    """
    page_id = page_image.relative_to(source_root).with_suffix("").as_posix()
    rows = parse_yolo_rows(label_path.read_text(encoding="utf-8").splitlines())
    if limit is not None:
        rows = rows[:limit]
    with Image.open(page_image) as handle:
        page = handle.convert("RGB")
    return PageCrops(
        page_id=page_id,
        image_path=page_image,
        label_path=label_path,
        image_size=(page.width, page.height),
        crops=tuple(crop_from_row(page_id, page_image, page, row, scale) for row in rows),
    )


def _softmax_top(logits: np.ndarray, vocabulary: list[str], k: int) -> list[dict[str, object]]:
    row = np.asarray(logits, dtype=np.float64)
    shifted = row - row.max()
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum()
    order = np.argsort(-row)[:k]
    special = {0: "<pad>", 1: "<sos>", 2: "<eos>"}
    tokens = []
    for token_id in order:
        index = int(token_id)
        if index in special:
            token = special[index]
        else:
            token = vocabulary[index - 3]
        tokens.append(
            {
                "token_id": index,
                "token": token,
                "logit": float(row[index]),
                "probability": float(probabilities[index]),
            }
        )
    return tokens


def top_tokens_for(
    runtime: RecognizerRuntime,
    crops: tuple[RecognitionCrop, ...],
    vocabulary: list[str],
    *,
    prefix_id: int,
    direction: str,
    k: int = 5,
) -> list[dict[str, object]]:
    """Score the next token for every crop under one single-token prefix.

    Args:
        runtime: Configured adapter around the supplied recognizer.
        crops: Crops to score.
        vocabulary: Token strings in checkpoint order.
        prefix_id: ``sos_idx`` for left-to-right or ``eos_idx`` for right-to-left.
        direction: Label recorded in the output, ``"ltr"`` or ``"rtl"``.
        k: Number of candidate tokens to keep per crop.

    Returns:
        One record per crop, in input order.
    """
    import torch

    config = runtime.config
    device = str(config.inference.get("device", "cpu"))
    batch_size = int(config.inference.get("batch_size", 32))
    records: list[dict[str, object]] = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        tensor = torch.stack([preprocess(crop, config) for crop in batch]).to(device)
        prefixes = torch.full((len(batch), 1), prefix_id, dtype=torch.long, device=device)
        logits = runtime.next_token_logits(tensor, prefixes).float().cpu().numpy()
        for crop, row in zip(batch, logits):
            records.append(
                {
                    "page_id": crop.page_id,
                    "box_id": crop.box_id,
                    "direction": direction,
                    "prefix": [prefix_id],
                    "confidence": crop.confidence,
                    "normalized_box": list(crop.normalized_box),
                    "expanded_box": list(crop.expanded_box),
                    "top": _softmax_top(row, vocabulary, k),
                }
            )
    return records


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """Write records as UTF-8 JSON Lines, refusing to silently replace a report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        raise FileExistsError(f"refusing to overwrite existing report: {path}")
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def render_character_crop(character: str, font_path: Path, size: int = 256) -> Image.Image:
    """Render one character on white with a bundled font at a square size.

    Args:
        character: Single character to draw.
        font_path: Bundled CJK/Nom font file.
        size: Square side in pixels.

    Returns:
        An RGB image of the character, matching the page-crop colour convention.
    """
    font = ImageFont.truetype(str(font_path), int(size * 0.8))
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), character, font=font)
    draw.text(
        ((size - (right - left)) / 2 - left, (size - (bottom - top)) / 2 - top),
        character,
        fill="black",
        font=font,
    )
    return image


def describe_environment(config: RecognitionConfig, vocabulary: list[str]) -> dict[str, object]:
    """Return the provenance Week 6 must document for the forward pass."""
    checkpoint = config.paths["recognizer_checkpoint"]
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "checkpoint": checkpoint.as_posix(),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": digest.hexdigest(),
        "vocabulary": config.paths["vocabulary"].as_posix(),
        "vocabulary_size": len(vocabulary),
        "checkpoint_vocabulary_size": config.model.get("vocab_size"),
        "sos_idx": config.sos_idx,
        "eos_idx": config.eos_idx,
        "pad_idx": int(config.model["pad_idx"]),
        "preprocessing": dict(config.preprocessing),
        "device": config.inference.get("device"),
        "batch_size": config.inference.get("batch_size"),
        "prefix_ltr": [config.sos_idx],
        "prefix_rtl": [config.eos_idx],
    }
