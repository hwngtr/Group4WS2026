"""Week 7: deduplicate token sequences and look up IDS."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("/data/projectg4/nom-ocr-project")
COURSE = Path("/data/projectg4/project-ws2026-week6")

VOCAB_PATH = COURSE / "nom-ids/vocab_ids.txt"
IDS_PATH = COURSE / "nom-ids/ids_exp.txt"

OUTPUT = ROOT / "runs/week7_recognition"

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>"]


def load_vocabulary(path):
    tokens = path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(tokens) == 469
    assert len(set(tokens)) == len(tokens)

    return SPECIAL_TOKENS + tokens


def load_expanded_ids(path):
    mapping = {}

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        fields = line.split("\t")

        if len(fields) < 2:
            raise ValueError(f"Invalid IDS row: {line!r}")

        char, ids = fields[:2]

        mapping[char] = ids

    return mapping


def build_reverse_mapping(mapping):
    reverse = defaultdict(list)

    for char, ids in mapping.items():
        reverse[ids].append(char)

    return dict(reverse)


def deduplicate_sequences(sequences):
    unique = []
    lookup = {}
    indices = []

    for tokens in sequences:
        key = tuple(tokens)

        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(key)

        indices.append(lookup[key])

    return unique, indices


def compose_ids(tokens, vocabulary):
    parts = []

    for token in tokens:

        if not 3 <= token < len(vocabulary):
            raise ValueError(f"Invalid IDS token: {token}")

        parts.append(vocabulary[token])

    return "".join(parts)


def lookup_sequences(sequences, vocabulary, reverse):
    unique, indices = deduplicate_sequences(sequences)

    resolved = []

    for tokens in unique:
        ids = compose_ids(tokens, vocabulary)

        resolved.append({
            "tokens": list(tokens),
            "ids": ids,
            "unicode_candidates": list(
                reverse.get(ids, [])
            ),
        })

    results = [resolved[i] for i in indices]

    return results, len(unique)


def test_lookup():

    vocabulary = SPECIAL_TOKENS + [
        "⿰", "木", "人"
    ]

    mapping = {
        "林": "⿰木木",
        "内": "⿰木人",
        "內": "⿰木人",
    }

    reverse = build_reverse_mapping(mapping)

    sequences = [
        [3, 4, 4],
        [3, 4, 5],
        [3, 4, 4],
        [5, 5, 5],
        [],
    ]

    results, unique_count = lookup_sequences(
        sequences, vocabulary, reverse
    )

    assert unique_count == 4
    assert len(results) == 5

    assert results[0]["unicode_candidates"] == ["林"]
    assert results[1]["unicode_candidates"] == ["内", "內"]
    assert results[0] == results[2]
    assert results[3]["unicode_candidates"] == []
    assert results[4]["unicode_candidates"] == []

    print("Single candidate: PASSED")
    print("Multiple candidates: PASSED")
    print("Candidate order: PASSED")
    print("Deduplication: PASSED")
    print("Unmatched IDS: PASSED")
    print("Empty sequence: PASSED")
    print("Preserve all records: PASSED")


def main():

    test_lookup()

    vocabulary = load_vocabulary(VOCAB_PATH)

    reference_vocab_path = Path(
        "/data/projectg4/models/nom-ids/vocab_ids.txt"
    )

    reference_vocab = load_vocabulary(
        reference_vocab_path
    )

    assert vocabulary == reference_vocab, (
        "Course and reference vocabulary differ"
    )

    mapping = load_expanded_ids(IDS_PATH)
    reverse = build_reverse_mapping(mapping)

    print("\n===== OFFICIAL RESOURCES =====")
    print("Vocabulary size:", len(vocabulary))
    print("Dictionary characters:", len(mapping))
    print("Unique IDS strings:", len(reverse))
    print(
        "Ambiguous IDS strings:",
        sum(len(v) > 1 for v in reverse.values())
    )

    records = json.loads(
        (OUTPUT / "reference_comparison.json")
        .read_text(encoding="utf-8")
    )

    assert all(r["chosen_match"] for r in records)

    sequences = [
        r["our_tokens"] for r in records
    ]

    results, unique_count = lookup_sequences(
        sequences, vocabulary, reverse
    )

    output_records = []

    print("\n===== REFERENCE CROP LOOKUP =====")

    for source, result in zip(records, results):

        record = {
            "image_index": source["image_index"],
            **result,
        }

        output_records.append(record)

        print(
            f"Crop {record['image_index']:02d}: "
            f"IDS={record['ids']} | "
            f"Candidates={record['unicode_candidates']}"
        )

    single = sum(
        len(r["unicode_candidates"]) == 1
        for r in output_records
    )

    ambiguous = sum(
        len(r["unicode_candidates"]) > 1
        for r in output_records
    )

    unmatched = sum(
        not r["unicode_candidates"]
        for r in output_records
    )

    assert len(output_records) == len(records)
    assert single + ambiguous + unmatched == len(records)

    path = OUTPUT / "reference_unicode_lookup.json"

    path.write_text(
        json.dumps(
            output_records,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SUMMARY =====")
    print("Input sequences:", len(sequences))
    print("Unique sequences:", unique_count)
    print("Single candidate:", single)
    print("Ambiguous:", ambiguous)
    print("Unmatched:", unmatched)
    print("Output:", path)
    print("IDS LOOKUP: PASSED")


if __name__ == "__main__":
    main()
