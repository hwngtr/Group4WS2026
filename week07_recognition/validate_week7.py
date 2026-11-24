"""Validate the completed Week 7 recognition output."""

import json
import hashlib
import math
from collections import Counter
from pathlib import Path

from week7_ids_lookup import (
    load_vocabulary,
    load_expanded_ids,
    build_reverse_mapping,
    compose_ids,
    VOCAB_PATH,
    IDS_PATH,
)

ROOT = Path("/data/projectg4/nom-ocr-project")
OUTPUT = ROOT / "runs/week7_recognition/full_v1"

LABELS = Path(
    "/data/projectg4/predictions/week04-nomnaocr/labels"
)

vocabulary = load_vocabulary(VOCAB_PATH)
reverse = build_reverse_mapping(
    load_expanded_ids(IDS_PATH)
)

expected = json.loads(
    (OUTPUT / "summary.json").read_text()
)

total = Counter()

pages = set()
all_boxes = set()

markers = sorted(
    (OUTPUT / "pages").rglob("*.done.json")
)

assert len(markers) == 2953


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for index, marker in enumerate(markers, 1):

    summary = json.loads(marker.read_text())

    prediction = marker.with_name(
        marker.name.removesuffix(".done.json") + ".jsonl"
    )

    assert sha256(prediction) == summary["output_sha256"]

    relative = marker.relative_to(
        OUTPUT / "pages"
    ).as_posix().removesuffix(".done.json")

    label = LABELS / Path(relative).with_suffix(".txt")

    assert sha256(label) == summary["label_sha256"]

    boxes = {
        i: list(map(float, line.split()))
        for i, line in enumerate(
            label.read_text().splitlines()
        )
        if line.strip()
    }

    page_id = summary["page_id"]

    assert page_id not in pages
    pages.add(page_id)

    counts = Counter()

    seen = set()

    with prediction.open(encoding="utf-8") as f:

        for line in f:

            r = json.loads(line)

            assert r["page_id"] == page_id

            box_id = r["box_id"]
            key = (page_id, box_id)

            assert key not in all_boxes
            all_boxes.add(key)
            seen.add(box_id)

            cls, x, y, w, h, conf = boxes[box_id]

            assert r["normalized_box"] == [x, y, w, h]
            assert r["confidence"] == conf
            assert r["class_id"] == int(cls)

            for d in ("l2r", "r2l"):
                h = r[d]

                assert all(
                    math.isfinite(h[k])
                    for k in ("own", "cross", "score")
                )

                assert math.isclose(
                    h["score"],
                    (h["own"] + h["cross"])
                    / max(len(h["tokens"]), 1),
                    abs_tol=1e-7,
                )

                if not h["stopped"]:
                    counts[f"{d}_not_stopped"] += 1

            best = (
                "l2r"
                if r["l2r"]["score"] >= r["r2l"]["score"]
                else "r2l"
            )

            assert r["winning_direction"] == best

            assert r["chosen_tokens"] == r[best]["tokens"]

            ids = compose_ids(
                r["chosen_tokens"], vocabulary
            )

            assert ids == r["chosen_ids"]

            candidates = list(reverse.get(ids, []))

            assert candidates == r["unicode_candidates"]

            if not candidates:
                counts["unmatched"] += 1
            elif len(candidates) == 1:
                counts["single_candidate"] += 1
            else:
                counts["ambiguous"] += 1

            agreement = (
                r["l2r"]["tokens"] == r["r2l"]["tokens"]
            )

            assert r["agreement"] == agreement

            if agreement:
                counts["direction_agreement"] += 1
            else:
                counts[f"{best}_wins"] += 1

            counts["output_records"] += 1

    assert seen == set(boxes)

    counts["input_boxes"] = len(boxes)

    for key, value in counts.items():
        assert summary[key] == value, (page_id, key)

    total.update(counts)

    if index % 250 == 0 or index == len(markers):
        print(
            f"Validated: {index}/2953 pages",
            flush=True,
        )

total["pages"] = len(pages)
total["empty_pages"] = sum(
    json.loads(p.read_text())["input_boxes"] == 0
    for p in markers
)

assert len(all_boxes) == 472338

for key, value in expected.items():
    assert total[key] == value, (key, total[key], value)

report = {
    "status": "PASSED",
    "validated_pages": len(pages),
    "validated_boxes": len(all_boxes),
    "duplicate_box_ids": 0,
    "missing_boxes": 0,
    "summary": expected,
}

(OUTPUT / "validation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n===== FINAL VALIDATION =====")
print(json.dumps(report, indent=2))
print("WEEK 7 VALIDATION: PASSED")
