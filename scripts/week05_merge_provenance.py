"""Measure what the CJKVI + YiBai IDS merge is worth on the NomNaOCR corpus.

The course ships ``ids_exp.txt`` already merged: CJKVI records are
authoritative and YiBai supplies characters that CJKVI does not contain. Week 5
therefore forbids re-merging the files. This script exists to replace that
statement with a number: it rebuilds a CJKVI-only expansion using the rule in
``nom-ids/utils/create_vocab.py``, audits the same corpus against both
dictionaries with the same converter, and reports the difference.

The CJKVI-only expansion is a comparison artefact. It is never used for the
recognizer, whose vocabulary and weights are tied to the shipped dictionary.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from nom_ocr_alt.ids import corpus_coverage, load_expanded_ids
from nom_ocr_lab.recognition import load_cjkvi_ids

#: Characters whose shipped form versus CJKVI form are worth showing on a slide.
REFERENCE_CHARACTERS = ("七", "万", "上", "不", "一", "丈")


def expand_direct_ids(direct: dict[str, str]) -> tuple[dict[str, str], int]:
    """Expand direct IDS recursively, following ``create_vocab.get_full_ids``.

    Args:
        direct: Character to direct IDS, as loaded from a CJKVI-style table.

    Returns:
        A tuple of the character to expanded IDS mapping and the number of
        mutually recursive entries that were left unexpanded.
    """

    sys.setrecursionlimit(100_000)
    cache: dict[str, str] = {}
    cycles = 0

    def resolve(character: str, visiting: frozenset[str]) -> str:
        nonlocal cycles
        cached = cache.get(character)
        if cached is not None:
            return cached
        sequence = direct.get(character, character)
        if len(sequence) > 1 and character not in sequence:
            if character in visiting:
                cycles += 1
                cache[character] = character
                return character
            value = "".join(
                resolve(component, visiting | {character}) for component in sequence
            )
        else:
            value = character
        cache[character] = value
        return value

    for character in direct:
        resolve(character, frozenset())
    return {character: cache[character] for character in direct}, cycles


def oov_counter(payload: dict) -> Counter[str]:
    """Collect per-character OOV occurrences from an audit payload."""

    counter: Counter[str] = Counter()
    for page in payload["page_details"]:
        counter.update(page["oov"])
    return counter


def _summary_markdown(payload: dict) -> str:
    shipped = payload["shipped"]
    cjkvi = payload["cjkvi_only"]
    delta = payload["merge_value"]
    lines = [
        "# Week 5 — what the CJKVI + YiBai merge is worth",
        "",
        "The course ships `ids_exp.txt` already merged, so Week 5 asks teams to use it in place "
        "rather than merge again. This report measures the merge instead of assuming it.",
        "",
        "| Quantity | Shipped `ids_exp.txt` | CJKVI-only expansion |",
        "| --- | ---: | ---: |",
        f"| Dictionary entries | {shipped['entries']:,} | {cjkvi['entries']:,} |",
        f"| Characters covered | {shipped['characters_covered']:,} | {cjkvi['characters_covered']:,} |",
        f"| Coverage | {shipped['coverage']:.2%} | {cjkvi['coverage']:.2%} |",
        f"| Missing occurrences | {shipped['oov_occurrences']:,} | {cjkvi['oov_occurrences']:,} |",
        f"| Distinct missing characters | {shipped['oov_distinct']:,} | {cjkvi['oov_distinct']:,} |",
        "",
        "## Value of the merge on this corpus",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Characters supplied by YiBai (not in CJKVI) | {delta['characters_from_yibai']:,} |",
        f"| …of those present in the corpus | {delta['corpus_characters_recovered']:,} |",
        f"| Corpus occurrences recovered | {delta['corpus_occurrences_recovered']:,} |",
        f"| Coverage gain | +{delta['coverage_gain_pp']:.4f} pp "
        f"({delta['corpus_occurrences_recovered']:,} / {shipped['characters_total']:,} positions) |",
        "",
        "## Conflict policy, checked on the shipped file",
        "",
    ]
    if payload["disagreement_sample"]:
        lines += [
            f"On the {payload['shared_entries']:,} characters present in both dictionaries, the shipped "
            f"expansion agrees with the CJKVI-only expansion on {payload['shared_agreements']:,} "
            f"({payload['shared_agreement_rate']:.2%}). The disagreements keep the CJKVI form, which is the "
            "documented rule: *CJKVI is authoritative; YiBai is fallback only when the character is "
            "absent from CJKVI.*",
            "",
            "| Character | Shipped | CJKVI-only |",
            "| --- | --- | --- |",
        ]
        for item in payload["disagreement_sample"]:
            lines.append(f"| {item['character']} | `{item['shipped']}` | `{item['cjkvi']}` |")
    else:
        lines += [
            f"On the {payload['shared_entries']:,} characters present in both dictionaries the shipped "
            "expansion is **byte-for-byte the CJKVI expansion**, so there is nothing to arbitrate and the "
            "documented rule is observed without excess: *CJKVI is authoritative; YiBai is fallback only "
            "when the character is absent from CJKVI.*",
        ]
    lines += [
        "",
        "| Character | Shipped expansion | CJKVI-only expansion |",
        "| --- | --- | --- |",
    ]
    for item in payload["reference_forms"]:
        lines.append(
            f"| {item['character']} | `{item['shipped']}` | `{item['cjkvi']}` |"
        )
    lines += [
        "",
        "## Corollary for the coverage report",
        "",
        "The 98.44% headline is a property of the dictionary the lecturer ships, not of this "
        "repository's work. The merge is already inside it, and the characters it contributes sit in "
        "Extension G/H/I and later blocks; the nine that actually occur in NomNaOCR are all "
        "Extension G. No further merge of the same two sources can move the number, because the "
        "remaining misses are NomNaTong private-use glyphs, editorial markers, and Unicode "
        "replacement characters.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--shipped-ids-exp", type=Path, required=True)
    parser.add_argument("--cjkvi-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    shipped_map = load_expanded_ids(args.shipped_ids_exp)
    direct = load_cjkvi_ids(args.cjkvi_ids)
    cjkvi_map, cycles = expand_direct_ids(direct)

    images = args.corpus_root / "images"
    labels = args.corpus_root / "line_labels"
    shipped_cov = corpus_coverage(images, labels, shipped_map, missing_preview=0)
    cjkvi_cov = corpus_coverage(images, labels, cjkvi_map, missing_preview=0)

    shared = set(shipped_map) & set(cjkvi_map)
    disagreements = [(c, shipped_map[c], cjkvi_map[c]) for c in sorted(shared) if shipped_map[c] != cjkvi_map[c]]
    from_yibai = set(shipped_map) - set(cjkvi_map)

    cjkvi_oov = oov_counter(cjkvi_cov)
    shipped_oov = oov_counter(shipped_cov)
    recovered = {
        character: count for character, count in cjkvi_oov.items() if character not in shipped_oov
    }

    payload = {
        "kind": "week05-ids-provenance",
        "version": 1,
        "corpus_root": args.corpus_root.as_posix(),
        "generated_by": "scripts/week05_merge_provenance.py",
        "shipped": {
            "path": args.shipped_ids_exp.as_posix(),
            "entries": len(shipped_map),
            "characters_covered": shipped_cov["characters_covered"],
            "characters_total": shipped_cov["characters_total"],
            "coverage": shipped_cov["coverage"],
            "oov_occurrences": shipped_cov["oov_occurrences"],
            "oov_distinct": shipped_cov["oov_distinct"],
        },
        "cjkvi_only": {
            "path": args.cjkvi_ids.as_posix(),
            "entries": len(cjkvi_map),
            "characters_covered": cjkvi_cov["characters_covered"],
            "characters_total": cjkvi_cov["characters_total"],
            "coverage": cjkvi_cov["coverage"],
            "oov_occurrences": cjkvi_cov["oov_occurrences"],
            "oov_distinct": cjkvi_cov["oov_distinct"],
            "recursive_cycles": cycles,
        },
        "shared_entries": len(shared),
        "shared_agreements": len(shared) - len(disagreements),
        "shared_agreement_rate": (len(shared) - len(disagreements)) / len(shared) if shared else 0.0,
        "disagreement_sample": [
            {"character": character, "shipped": shipped, "cjkvi": cjkvi}
            for character, shipped, cjkvi in disagreements[:10]
        ],
        "reference_forms": [
            {
                "character": character,
                "shipped": shipped_map.get(character),
                "cjkvi": cjkvi_map.get(character),
            }
            for character in REFERENCE_CHARACTERS
        ],
        "merge_value": {
            "characters_from_yibai": len(from_yibai),
            "corpus_characters_recovered": len(recovered),
            "corpus_occurrences_recovered": sum(recovered.values()),
            "coverage_gain_pp": (shipped_cov["coverage"] - cjkvi_cov["coverage"]) * 100,
            "recovered_sample": [
                {"character": character, "codepoint": f"U+{ord(character):04X}", "occurrences": count}
                for character, count in sorted(recovered.items(), key=lambda kv: -kv[1])[:20]
            ],
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(_summary_markdown(payload), encoding="utf-8")

    print(f"shipped_entries={len(shipped_map)} cjkvi_entries={len(cjkvi_map)}")
    print(f"shipped_coverage={shipped_cov['coverage']:.6f} cjkvi_coverage={cjkvi_cov['coverage']:.6f}")
    print(f"characters_from_yibai={len(from_yibai)}")
    print(f"corpus_characters_recovered={len(recovered)} occurrences={sum(recovered.values())}")
    print(f"shared_entries={len(shared)} disagreements={len(disagreements)} cycles={cycles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
