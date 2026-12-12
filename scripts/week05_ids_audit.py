"""Corpus-wide IDS coverage audit for Week 5.

Scans every page of the read-only NomNaOCR corpus, converts each line
transcription to expanded IDS with the course converter, and records both the
headline coverage and every page/character location that has no IDS target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from nom_ocr_alt.ids import corpus_coverage, load_expanded_ids, load_vocabulary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary_markdown(payload: dict, resources: dict, missing_preview: int) -> str:
    top = payload["top_missing"]
    lines = [
        "# Week 5 — corpus-wide IDS coverage",
        "",
        f"Corpus: `{payload['corpus_root']}`",
        "",
        "| Quantity | Value |",
        "| --- | --- |",
        f"| Pages scanned | {payload['pages_scanned']:,} |",
        f"| Characters (non-whitespace code points) | {payload['characters_total']:,} |",
        f"| Covered by expanded IDS | {payload['characters_covered']:,} |",
        f"| Coverage | {payload['coverage']:.2%} |",
        f"| Coverage excluding punctuation/marker/PUA codepoints | {payload['coverage_ideograph_only']:.2%} |",
        f"| Missing IDS occurrences | {payload['oov_occurrences']:,} |",
        f"| Distinct missing characters | {payload['oov_distinct']:,} |",
        f"| Pages containing a missing character | {payload['pages_with_oov']:,} |",
        "",
        "## What the gap is made of",
        "",
        "| Category | Occurrences | Distinct | Most frequent |",
        "| --- | ---: | ---: | --- |",
    ]
    for category, entry in payload["oov_categories"].items():
        example = ", ".join(
            f"{item['character']} ({item['codepoint']}, {item['occurrences']})" for item in entry["top"][:3]
        )
        lines.append(
            f"| {category} | {entry['occurrences']:,} | {entry['distinct']:,} | {example} |"
        )
    lines += [
        "",
        "Only the `ideograph` row is a dictionary gap that a character identity could ever fix. "
        "`punctuation` covers editorial markers transcribed into the text (`#`, `?`), and "
        "`private-use` covers font-encoded glyph codes in the NomNaTong private range; neither is "
        "a recognition target, so the ideograph-only coverage above is the fair number to plan against.",
        "",
        "## Inputs (used in place, never modified)",
        "",
        "| File | Bytes | SHA256 |",
        "| --- | ---: | --- |",
    ]
    for name, entry in resources.items():
        lines.append(f"| `{name}` | {entry['bytes']:,} | `{entry['sha256'][:16]}…` |")
    lines += [
        "",
        f"## {len(top)} most frequent missing characters",
        "",
        "| Character | Codepoint | Occurrences | Representative page |",
        "| --- | --- | ---: | --- |",
    ]
    for item in top[:missing_preview]:
        lines.append(
            f"| {item['character']} | {item['codepoint']} | {item['occurrences']:,} "
            f"| `{item['page_id']}` |"
        )
    lines += [
        "",
        "Every page containing an OOV character, with per-character counts and both source "
        "paths, is listed under `page_details` in the JSON report next to this file.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--ids-exp", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--missing-preview", type=int, default=10)
    args = parser.parse_args()

    expanded = load_expanded_ids(args.ids_exp)
    vocabulary = load_vocabulary(args.vocabulary)
    payload = corpus_coverage(
        args.corpus_root / "images",
        args.corpus_root / "line_labels",
        expanded,
        missing_preview=args.missing_preview,
    )
    resources = {
        name: {"bytes": path.stat().st_size, "sha256": _sha256(path), "path": path.as_posix()}
        for name, path in (("ids_exp.txt", args.ids_exp), ("vocab_ids.txt", args.vocabulary))
    }
    payload["resources"] = resources
    payload["expanded_entries"] = len(expanded)
    payload["vocabulary_size"] = len(vocabulary)
    payload["generated_by"] = "scripts/week05_ids_audit.py"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        _summary_markdown(payload, resources, args.missing_preview), encoding="utf-8"
    )

    print(f"pages_scanned={payload['pages_scanned']}")
    print(f"characters_total={payload['characters_total']}")
    print(f"coverage={payload['coverage']:.6f}")
    print(f"oov_occurrences={payload['oov_occurrences']} distinct={payload['oov_distinct']}")
    print(f"pages_with_oov={payload['pages_with_oov']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
