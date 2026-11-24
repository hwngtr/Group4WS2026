"""Week 7: bidirectional recognition on detector crops."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from week7_bidirectional import bidirectional_decode_batch
from week7_ids_lookup import (
    load_vocabulary,
    load_expanded_ids,
    build_reverse_mapping,
    lookup_sequences,
    VOCAB_PATH,
    IDS_PATH,
)

ROOT = Path("/data/projectg4/nom-ocr-project")
COURSE = Path("/data/projectg4/project-ws2026-week6")
CONFIG = Path("/data/projectg4/private_configs/recognition.yaml")

sys.path.insert(0, str(COURSE / "src"))

from nom_ocr_lab.recognition_runtime import (
    load_config,
    RecognizerRuntime,
)


def preprocess(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize(
            (128, 128),
            Image.Resampling.BILINEAR,
        )
        image = ImageOps.invert(image)

        array = np.array(image, dtype=np.float32) / 255.0

    return torch.from_numpy(array).permute(2, 0, 1)


@torch.inference_mode()
def decode_batch(model, images, max_length):

    image_mask = torch.zeros(
        images.shape[0],
        *images.shape[2:],
        dtype=torch.long,
        device=images.device,
    )

    feature, mask = model.bttr.encoder(
        images, image_mask
    )

    def teacher_forced_logits(indices, prefixes):

        index = torch.tensor(
            indices,
            dtype=torch.long,
            device=images.device,
        )

        target = torch.tensor(
            prefixes,
            dtype=torch.long,
            device=images.device,
        )

        return model.bttr.decoder(
            feature[index],
            mask[index],
            target,
        )

    def next_token_logits(indices, prefixes):
        return teacher_forced_logits(
            indices, prefixes
        )[:, -1, :]

    return bidirectional_decode_batch(
        next_token_logits,
        teacher_forced_logits,
        list(range(len(images))),
        sos_idx=1,
        eos_idx=2,
        pad_idx=0,
        max_length=max_length,
        alpha=1.0,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--page",
        default="Luc Van Tien/nlvnpf-0059-002.jpg",
    )

    parser.add_argument(
        "--batch-size", type=int, default=16
    )

    parser.add_argument(
        "--max-length", type=int, default=63
    )

    args = parser.parse_args()

    page = Path(args.page).with_suffix("")

    manifest = (
        ROOT / "runs/week6_recognition/detector_crops"
        / page / "manifest.jsonl"
    )

    output = (
        ROOT / "runs/week7_recognition/pages" / page
    )

    output.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in manifest.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert records
    assert len({r["box_id"] for r in records}) == len(records)

    vocabulary = load_vocabulary(VOCAB_PATH)

    reverse = build_reverse_mapping(
        load_expanded_ids(IDS_PATH)
    )

    assert torch.cuda.is_available(), "GPU required"

    device = torch.device("cuda:0")

    config = load_config(CONFIG, require_files=True)
    runtime = RecognizerRuntime(config)

    model = runtime.backend.model.to(device).eval()

    print("Device:", next(model.parameters()).device)
    print("Page:", args.page)
    print("Detector boxes:", len(records))
    print("Batch size:", args.batch_size)
    print("Max length:", args.max_length)

    predictions = []

    for start in range(0, len(records), args.batch_size):

        batch = records[start:start + args.batch_size]

        images = []

        for record in batch:
            path = Path(record["crop_path"])

            if not path.is_absolute():
                path = ROOT / path

            images.append(preprocess(path))

        images = torch.stack(images).to(device)

        results = decode_batch(
            model, images, args.max_length
        )

        assert len(results) == len(batch)

        predictions.extend(results)

        print(
            f"Decoded: {len(predictions)}/{len(records)}",
            flush=True,
        )

    sequences = [r["tokens"] for r in predictions]

    looked_up, unique_count = lookup_sequences(
        sequences, vocabulary, reverse
    )

    final = []

    for source, prediction, lookup in zip(
        records, predictions, looked_up
    ):

        final.append({
            **source,
            "winning_direction": prediction["best"],
            "agreement": prediction["agreement"],
            "l2r": asdict(prediction["l2r"]),
            "r2l": asdict(prediction["r2l"]),
            "chosen_tokens": lookup["tokens"],
            "chosen_ids": lookup["ids"],
            "unicode_candidates": lookup["unicode_candidates"],
        })

    assert len(final) == len(records)

    single = sum(
        len(r["unicode_candidates"]) == 1
        for r in final
    )

    ambiguous = sum(
        len(r["unicode_candidates"]) > 1
        for r in final
    )

    unmatched = sum(
        not r["unicode_candidates"]
        for r in final
    )

    agreement = sum(r["agreement"] for r in final)

    l2r_wins = sum(
        not r["agreement"]
        and r["winning_direction"] == "l2r"
        for r in final
    )

    r2l_wins = sum(
        not r["agreement"]
        and r["winning_direction"] == "r2l"
        for r in final
    )

    assert single + ambiguous + unmatched == len(final)

    assert agreement + l2r_wins + r2l_wins == len(final)

    summary = {
        "page": args.page,
        "input_boxes": len(records),
        "output_records": len(final),
        "unique_sequences": unique_count,
        "single_candidate": single,
        "ambiguous": ambiguous,
        "unmatched": unmatched,
        "direction_agreement": agreement,
        "l2r_wins_on_disagreement": l2r_wins,
        "r2l_wins_on_disagreement": r2l_wins,
        "l2r_not_stopped": sum(
            not r["l2r"]["stopped"] for r in final
        ),
        "r2l_not_stopped": sum(
            not r["r2l"]["stopped"] for r in final
        ),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
    }

    with (output / "recognition.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for record in final:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== PAGE RECOGNITION SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\nOutput:", output)
    print("PAGE RECOGNITION: PASSED")


if __name__ == "__main__":
    main()
