#!/usr/bin/env python3
"""Map NomNaOCR line text to IDS and report dictionary coverage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def load_ids(path: Path) -> dict[str, dict]:
    mapping: dict[str, dict] = {}
    handle = sys.stdin if str(path) == "-" else path.open(encoding="utf-8")
    with handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 3 or not fields[1]:
                continue
            character = fields[1]
            sequences = [value for value in fields[2:] if value]
            mapping.setdefault(character, {
                "codepoint": fields[0],
                "primary": sequences[0],
                "alternatives": sequences[1:],
                "source_line": line_number,
            })
    return mapping


def iter_line_records(path: Path):
    for label_path in sorted(path.rglob("*.txt")):
        with label_path.open(encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                fields = raw_line.rstrip("\r\n").split(",", 8)
                if len(fields) == 9:
                    yield label_path.stem, line_number, fields[8]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--line-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids_map = load_ids(args.ids)
    args.output.mkdir(parents=True, exist_ok=True)
    total = found = lines = 0
    pages: set[str] = set()
    missing = Counter()

    with (args.output / "character_ids.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["page", "line", "index", "character", "ids", "found"])
        for page, line_number, text in iter_line_records(args.line_labels):
            pages.add(page)
            lines += 1
            for index, character in enumerate(text):
                if character.isspace():
                    continue
                record = ids_map.get(character)
                is_found = record is not None
                total += 1
                found += int(is_found)
                if not is_found:
                    missing[character] += 1
                writer.writerow([page, line_number, index, character,
                                 record["primary"] if record else "", int(is_found)])

    with (args.output / "missing_characters.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["character", "count"])
        writer.writerows(missing.most_common())

    summary = {
        "ids_dictionary": str(args.ids),
        "line_labels": str(args.line_labels),
        "pages": len(pages),
        "lines": lines,
        "characters": total,
        "characters_found": found,
        "characters_missing": total - found,
        "coverage_percent": round(100.0 * found / total, 4) if total else 0.0,
    }
    (args.output / "coverage.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
