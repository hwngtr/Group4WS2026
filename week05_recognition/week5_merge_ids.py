#!/usr/bin/env python3
"""Merge CJKVI IDS with a selected Yi Bai IDS level (default: level 2)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YIBAI_DIR = ROOT / "resources/ids_sources/yibai-ids"
CJKVI_FILE = ROOT / "resources/ids_sources/cjkvi-ids/ids.txt"
OUT_DIR = ROOT / "resources/ids"
DEFAULT_YIBAI_LEVEL = 2


def yibai_path_for_level(level: int) -> Path:
    """Return the checked-in Yi Bai file for IDS level 0, 1, or 2."""
    if level not in {0, 1, 2}:
        raise ValueError(f"Unsupported Yi Bai IDS level: {level}")
    return YIBAI_DIR / f"ids_lv{level}.txt"


def split_values(value: str) -> list[str]:
    """Split a semicolon-delimited Yi Bai field into non-empty values."""
    return [item.strip() for item in value.split(";") if item.strip()]


def normalize(value: str) -> str:
    """Normalize an IDS string and remove source/variant annotations."""
    value = unicodedata.normalize("NFC", value.strip())
    value = "".join(value.split())
    value = re.sub(r"^\{[^}]*\}", "", value)
    value = re.sub(r"\[[A-Z]+\]$", "", value)
    while True:
        cleaned = re.sub(r"\([A-Za-z0-9.,_-]+\)$", "", value)
        if cleaned == value:
            break
        value = cleaned
    return value.strip()


def unique(values: list[str]) -> list[str]:
    """Normalize IDS values and preserve the first occurrence of each."""
    result = []
    seen = set()
    for value in values:
        value = normalize(value)
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def read_yibai(path: Path) -> tuple[dict[str, dict[str, list[str]]], int]:
    """Read Yi Bai primary and alternative IDS sequences from a level file."""
    data = defaultdict(lambda: {"primary": [], "alternatives": []})
    lines = 0
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 2 or not fields[0].strip():
                continue
            char = fields[0].strip()
            data[char]["primary"].extend(split_values(fields[1]))
            if len(fields) >= 3:
                data[char]["alternatives"].extend(split_values(fields[2]))
            lines += 1
    for record in data.values():
        record["primary"] = unique(record["primary"])
        record["alternatives"] = unique(record["alternatives"])
    return dict(data), lines


def read_cjkvi(path: Path) -> tuple[dict[str, dict[str, str | list[str]]], int]:
    """Read legacy CJKVI IDS rows; preserve its records as authoritative."""
    data = defaultdict(lambda: {"codepoint": "", "ids": []})
    lines = 0
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                continue
            codepoint, char = fields[0].strip(), fields[1].strip()
            if not char:
                continue
            data[char]["codepoint"] = data[char]["codepoint"] or codepoint
            for field in fields[2:]:
                data[char]["ids"].extend(split_values(field))
            lines += 1
    for record in data.values():
        record["ids"] = unique(record["ids"])
    return dict(data), lines


def get_codepoint(char: str, fallback: str = "") -> str:
    """Return a Unicode code-point label for a character or string."""
    if len(char) == 1:
        return f"U+{ord(char):04X}"
    return fallback or "-".join(f"U+{ord(value):04X}" for value in char)


@dataclass(frozen=True)
class MergeResult:
    """Merged dictionary rows and audit counts before serialization."""

    rows: list[list[str]]
    conflicts: list[list[str]]
    source_counts: dict[str, int]
    overlap: int
    yibai_missing_from_cjkvi: int
    yibai_records_written: int


def build_merged_rows(
    cjkvi: dict[str, dict[str, str | list[str]]],
    yibai: dict[str, dict[str, list[str]]],
) -> MergeResult:
    """Merge dictionaries while retaining CJKVI precedence on overlaps."""
    rows = []
    conflicts = []
    source_counts = {"CJKVI": 0, "YiBai fallback": 0}
    overlap = 0
    yibai_missing_from_cjkvi = 0
    yibai_records_written = 0

    for char in sorted(set(cjkvi) | set(yibai), key=ord):
        if char in cjkvi:
            ids = cjkvi[char]["ids"]
            codepoint = cjkvi[char]["codepoint"]
            source = "CJKVI"
        else:
            record = yibai[char]
            ids = unique(record["primary"] + record["alternatives"])
            codepoint = get_codepoint(char)
            source = "YiBai fallback"
            yibai_missing_from_cjkvi += 1

        if char in cjkvi and char in yibai:
            overlap += 1
            yi_ids = unique(yibai[char]["primary"] + yibai[char]["alternatives"])
            cjkvi_ids = cjkvi[char]["ids"]
            if set(yi_ids) != set(cjkvi_ids):
                conflicts.append([
                    char,
                    ";".join(cjkvi_ids),
                    ";".join(yi_ids),
                    "CJKVI retained; YiBai not imported",
                ])

        ids = [value for value in unique(ids) if not value.startswith("#")]
        if not ids:
            continue
        rows.append([codepoint or get_codepoint(char), char, *ids])
        source_counts[source] += 1
        if source == "YiBai fallback":
            yibai_records_written += 1

    return MergeResult(
        rows=rows,
        conflicts=conflicts,
        source_counts=source_counts,
        overlap=overlap,
        yibai_missing_from_cjkvi=yibai_missing_from_cjkvi,
        yibai_records_written=yibai_records_written,
    )


def output_location(path: Path) -> str:
    """Represent in-repository outputs relative to the repository root."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yibai-level", type=int, choices=(0, 1, 2), default=DEFAULT_YIBAI_LEVEL,
        help="Yi Bai IDS normalization level (default: 2)",
    )
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    yibai_file = yibai_path_for_level(args.yibai_level)
    yibai, yibai_lines = read_yibai(yibai_file)
    cjkvi, cjkvi_lines = read_cjkvi(CJKVI_FILE)
    result = build_merged_rows(cjkvi, yibai)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = args.output_dir / "ids_merged.tsv"
    conflicts_path = args.output_dir / "ids_conflicts.tsv"
    report_path = args.output_dir / "merge_report.json"

    with merged_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["#codepoint", "character", "primary_ids", "alternative_ids..."])
        writer.writerows(result.rows)

    with conflicts_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["character", "cjkvi_ids", "yibai_ids", "decision"])
        writer.writerows(result.conflicts)

    report = {
        "rule": "CJKVI is authoritative; Yi Bai is fallback only when the character is absent from CJKVI.",
        "yibai_level": args.yibai_level,
        "yibai_source": output_location(yibai_file),
        "cjkvi_source": output_location(CJKVI_FILE),
        "yibai_lines_loaded": yibai_lines,
        "cjkvi_lines_loaded": cjkvi_lines,
        "yibai_unique_characters": len(yibai),
        "cjkvi_unique_characters": len(cjkvi),
        "characters_present_in_both": result.overlap,
        "characters_added_from_yibai": result.yibai_missing_from_cjkvi,
        "yibai_fallback_records_written": result.yibai_records_written,
        "merged_records_written": len(result.rows),
        "overlap_differences_reported": len(result.conflicts),
        "records_by_source": result.source_counts,
        "outputs": {
            "merged": output_location(merged_path),
            "conflicts": output_location(conflicts_path),
            "report": output_location(report_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
