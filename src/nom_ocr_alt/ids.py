"""Reused IDS conversion plus corpus-wide coverage auditing for Week 5.

The converter is the course-provided implementation in
:mod:`nom_ocr_lab.recognition`. This module re-exports it instead of copying it,
so the repository has one converter whose behaviour cannot drift from the lab
reference, and adds the coverage audit that Week 5 asks for.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import unicodedata

from nom_ocr_lab.annotations import read_line_annotations
from nom_ocr_lab.recognition import (
    CharacterIDS,
    load_expanded_ids,
    load_vocabulary,
    reverse_ids,
    text_to_ids,
)

__all__ = [
    "IDS_OPERATORS",
    "CharacterIDS",
    "PageCoverage",
    "character_category",
    "classify_tokens",
    "corpus_coverage",
    "load_expanded_ids",
    "load_vocabulary",
    "page_coverage",
    "reverse_ids",
    "text_to_ids",
]

#: The twelve Ideographic Description Characters (U+2FF0-U+2FFB).
IDS_OPERATORS = frozenset("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def character_category(character: str) -> str:
    """Classify one character for the coverage audit.

    The NomNaOCR transcriptions mix ideographs with editorial markers and
    font-encoded glyphs, and these need different fixes: a missing ideograph is a
    dictionary gap, while a punctuation marker or a Private Use Area code is not a
    recognition target at all.

    Args:
        character: A single Unicode character.

    Returns:
        One of ``"ideograph"``, ``"punctuation"``, ``"private-use"``,
        ``"symbol"``, or ``"other"``.
    """
    codepoint = ord(character)
    if 0x3400 <= codepoint <= 0x4DBF or 0x4E00 <= codepoint <= 0x9FFF:
        return "ideograph"
    if 0xF900 <= codepoint <= 0xFAFF or 0x20000 <= codepoint <= 0x3FFFF:
        return "ideograph"
    if 0xE000 <= codepoint <= 0xF8FF or 0xF0000 <= codepoint <= 0x10FFFD:
        return "private-use"
    if unicodedata.category(character).startswith("P"):
        return "punctuation"
    if unicodedata.category(character).startswith("S"):
        return "symbol"
    return "other"


@dataclass(frozen=True)
class PageCoverage:
    """IDS coverage for one page of line transcriptions."""

    page_id: str
    image: str
    label: str
    characters: int
    covered: int
    oov_counts: dict[str, int]

    @property
    def oov_total(self) -> int:
        """Occurrences on this page that have no expanded IDS."""
        return sum(self.oov_counts.values())

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable record of this page's coverage."""
        return {
            "page_id": self.page_id,
            "image": self.image,
            "label": self.label,
            "characters": self.characters,
            "covered": self.covered,
            "oov_total": self.oov_total,
            "oov": dict(sorted(self.oov_counts.items(), key=lambda item: (-item[1], item[0]))),
        }


def classify_tokens(ids: str) -> list[tuple[str, bool]]:
    """Label each IDS character as an operator or a terminal component.

    Args:
        ids: An expanded IDS string such as ``"⿰日月"``.

    Returns:
        ``(token, is_operator)`` pairs in sequence order.
    """
    return [(token, token in IDS_OPERATORS) for token in ids]


def _scan_page(
    image_root: Path,
    line_label_root: Path,
    relative_image: Path,
    expanded: dict[str, str],
) -> PageCoverage:
    label_path = line_label_root / relative_image.with_suffix(".txt")
    if not label_path.is_file():
        raise FileNotFoundError(f"missing line transcription for {relative_image}: {label_path}")
    records = [
        record
        for annotation in read_line_annotations(label_path)
        for record in text_to_ids(annotation.text, expanded)
    ]
    oov = Counter(record.character for record in records if record.status == "oov")
    return PageCoverage(
        page_id=relative_image.with_suffix("").as_posix(),
        image=(image_root / relative_image).as_posix(),
        label=label_path.as_posix(),
        characters=len(records),
        covered=sum(record.status == "covered" for record in records),
        oov_counts=dict(oov),
    )


def page_coverage(
    image_root: Path,
    line_label_root: Path,
    relative_image: Path,
    expanded: dict[str, str],
) -> PageCoverage:
    """Audit IDS coverage for one page given its path relative to ``images``.

    Args:
        image_root: Directory holding corpus page images.
        line_label_root: Directory holding matching ``line_labels`` files.
        relative_image: Page path relative to ``image_root``, with its suffix.
        expanded: Expanded IDS mapping from ``ids_exp.txt``.

    Returns:
        Coverage counts and per-character OOV tallies for the page.
    """
    return _scan_page(image_root, line_label_root, relative_image, expanded)


def corpus_coverage(
    image_root: Path,
    line_label_root: Path,
    expanded: dict[str, str],
    *,
    missing_preview: int = 10,
) -> dict[str, object]:
    """Audit IDS coverage across every page of a NomNaOCR-shaped corpus.

    Every page must have a matching ``line_labels`` file; a missing one is an
    error because a silent skip would understate the coverage gap.

    Args:
        image_root: Directory holding corpus page images.
        line_label_root: Directory holding matching ``line_labels`` files.
        expanded: Expanded IDS mapping from ``ids_exp.txt``.
        missing_preview: How many of the most frequent OOV characters to detail.

    Returns:
        A JSON-serialisable payload with totals, the top missing characters and
        every page that contains at least one OOV character.
    """
    pages = sorted(
        path.relative_to(image_root)
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not pages:
        raise FileNotFoundError(f"no page images found below {image_root}")

    page_results = [_scan_page(image_root, line_label_root, page, expanded) for page in pages]
    characters = sum(page.characters for page in page_results)
    covered = sum(page.covered for page in page_results)
    oov_counts: Counter[str] = Counter()
    representatives: dict[str, PageCoverage] = {}
    for page in page_results:
        for character, occurrences in page.oov_counts.items():
            oov_counts[character] += occurrences
            representatives.setdefault(character, page)

    top_missing = [
        {
            "character": character,
            "codepoint": f"U+{ord(character):04X}",
            "occurrences": occurrences,
            "page_id": representatives[character].page_id,
            "image": representatives[character].image,
            "label": representatives[character].label,
        }
        for character, occurrences in oov_counts.most_common(missing_preview)
    ]
    pages_with_oov = [page.as_dict() for page in page_results if page.oov_counts]
    categories: dict[str, dict[str, object]] = {}
    for category in ("ideograph", "private-use", "punctuation", "symbol", "other"):
        members = [
            (character, occurrences)
            for character, occurrences in oov_counts.items()
            if character_category(character) == category
        ]
        if not members:
            continue
        categories[category] = {
            "occurrences": sum(occurrences for _, occurrences in members),
            "distinct": len(members),
            "top": [
                {
                    "character": character,
                    "codepoint": f"U+{ord(character):04X}",
                    "occurrences": occurrences,
                }
                for character, occurrences in sorted(members, key=lambda item: (-item[1], item[0]))[:5]
            ],
        }
    non_target_oov = sum(
        entry["occurrences"] for category, entry in categories.items() if category != "ideograph"
    )
    return {
        "kind": "ids-coverage",
        "version": 1,
        "corpus_root": image_root.parent.as_posix(),
        "pages_scanned": len(pages),
        "pages_with_oov": len(pages_with_oov),
        "characters_total": characters,
        "characters_covered": covered,
        "coverage": (covered / characters) if characters else 0.0,
        "coverage_ideograph_only": (
            covered / (characters - non_target_oov) if characters > non_target_oov else 0.0
        ),
        "oov_occurrences": sum(oov_counts.values()),
        "oov_distinct": len(oov_counts),
        "oov_categories": categories,
        "top_missing": top_missing,
        "page_details": pages_with_oov,
    }
