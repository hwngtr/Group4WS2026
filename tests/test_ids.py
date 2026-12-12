"""Tests for reused IDS conversion and corpus coverage auditing."""

from __future__ import annotations

import tempfile
from pathlib import Path

from nom_ocr_alt.ids import (
    IDS_OPERATORS,
    character_category,
    classify_tokens,
    corpus_coverage,
    load_expanded_ids,
    page_coverage,
    reverse_ids,
    text_to_ids,
)


def _ids_root() -> Path:
    import os

    configured = os.environ.get("COURSE_REPOSITORY")
    if configured:
        return Path(configured) / "nom-ids"
    return Path("/data/projectg4/project-ws2026-week6/nom-ids")


def test_reference_conversions() -> None:
    ids_root = _ids_root()
    assert (ids_root / "ids_exp.txt").is_file(), f"missing course IDS resources: {ids_root}"
    expanded = load_expanded_ids(ids_root / "ids_exp.txt")
    observed = {record.character: record.ids for record in text_to_ids("休好字明林", expanded)}
    assert observed == {
        "休": "⿰亻木",
        "好": "⿰女子",
        "字": "⿱宀子",
        "明": "⿰日月",
        "林": "⿰木木",
    }


def test_operator_and_terminal_classification() -> None:
    tokens = classify_tokens("⿰日月")
    assert tokens == [("⿰", True), ("日", False), ("月", False)]
    assert {token for token, is_operator in tokens if is_operator} == {"⿰"}
    assert {token for token, is_operator in tokens if not is_operator} == {"日", "月"}
    assert len(IDS_OPERATORS) == 12
    assert classify_tokens("⿱⿲⿳") == [("⿱", True), ("⿲", True), ("⿳", True)]


def test_reverse_lookup_keeps_every_candidate() -> None:
    reverse = reverse_ids({"日": "⿰日月", "明": "⿰日月", "月": "月"})
    assert reverse["⿰日月"] == ("日", "明")
    assert reverse["月"] == ("月",)


def test_text_to_ids_preserves_boundaries_and_skips_space() -> None:
    records = text_to_ids("明 月", {"明": "⿰日月", "月": "月"})
    assert [record.character for record in records] == ["明", "月"]
    assert records[0].codepoint == "U+660E"
    assert records[0].status == "covered"
    assert records[0].zi_tools_url.startswith("https://zi.tools/zi/")


def _write_page(root: Path, relative: str, text: str) -> None:
    image = root / "images" / relative
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"not-a-real-jpeg")
    label = root / "line_labels" / Path(relative).with_suffix(".txt")
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text(f"0,0,10,0,10,10,0,10,{text}\n", encoding="utf-8")


def test_corpus_coverage_reports_every_oov_location() -> None:
    expanded = {"日": "日", "月": "月"}
    missing = "龘"
    assert missing not in expanded
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        _write_page(root, "doc/covered.jpg", "日月")
        _write_page(root, "doc/oov.jpg", f"日月{missing}{missing}")
        payload = corpus_coverage(root / "images", root / "line_labels", expanded)
        assert payload["pages_scanned"] == 2
        assert payload["characters_total"] == 6
        assert payload["characters_covered"] == 4
        assert payload["oov_occurrences"] == 2
        assert payload["oov_distinct"] == 1
        assert payload["pages_with_oov"] == 1
        assert payload["page_details"][0]["page_id"] == "doc/oov"
        assert payload["page_details"][0]["oov"] == {missing: 2}
        assert payload["top_missing"][0]["character"] == missing
        assert payload["top_missing"][0]["label"].endswith("doc/oov.txt")


def test_one_page_coverage_matches_corpus_counts() -> None:
    expanded = {"日": "日"}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        _write_page(root, "p.jpg", "日龘")
        page = page_coverage(root / "images", root / "line_labels", Path("p.jpg"), expanded)
        assert page.characters == 2
        assert page.covered == 1
        assert page.oov_total == 1
        assert page.as_dict()["page_id"] == "p"


def test_character_categories_separate_markers_from_ideographs() -> None:
    assert character_category("明") == "ideograph"
    assert character_category("龘") == "ideograph"
    assert character_category("\U00020000") == "ideograph"
    assert character_category("#") == "punctuation"
    assert character_category("?") == "punctuation"
    assert character_category("\U000F047C") == "private-use"
    assert character_category("\U000F0000") == "private-use"


def test_missing_line_label_is_an_error() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        image = root / "images" / "lonely.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"x")
        try:
            corpus_coverage(root / "images", root / "line_labels", {"日": "日"})
        except FileNotFoundError as error:
            assert "lonely" in str(error)
        else:
            raise AssertionError("expected FileNotFoundError for a page without line labels")
