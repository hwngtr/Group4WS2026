"""Tests for crop parsing, geometry, and manifest helpers."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from nom_ocr_alt.crops import (
    CropBox,
    DetectorRow,
    crop_record,
    expanded_square_crop,
    normalized_to_pixel,
    parse_yolo_rows,
    write_manifest,
)


def test_parse_five_and_six_fields() -> None:
    rows = parse_yolo_rows(["2 0.5 0.5 0.2 0.4", "1 0.3 0.4 0.1 0.2 0.85"])
    assert rows[0] == DetectorRow(0, 2, (0.5, 0.5, 0.2, 0.4), None)
    assert rows[1].confidence == 0.85


def test_blank_lines_skip_and_ids_stable() -> None:
    rows = parse_yolo_rows(["", "0 0.5 0.5 0.2 0.2", "  \n", "1 0.4 0.4 0.1 0.1"])
    assert [row.box_id for row in rows] == [0, 1]
    assert [row.confidence for row in rows] == [None, None]


def test_malformed_rows_have_line_number() -> None:
    for line in ("0 0.5 0.5", "x 0.5 0.5 0.2 0.2", "0 0.5 0.5 0 0.2"):
        try:
            parse_yolo_rows(["", line])
        except ValueError as error:
            assert "line 2" in str(error)
        else:
            raise AssertionError(f"expected ValueError for {line!r}")


def test_normalized_to_pixel_rounding() -> None:
    # Exact-boundary case: 0.45 * 800 is 359.99999999999994 in binary floating point.
    assert normalized_to_pixel((0.5, 0.5, 0.2, 0.1), 1000, 800) == (400, 360, 600, 440)
    assert normalized_to_pixel((0.5, 0.5, 0.2, 0.125), 1000, 800) == (400, 350, 600, 450)
    assert normalized_to_pixel((0.1001, 0.1001, 0.1, 0.1), 1000, 800) == (50, 40, 151, 121)


def test_expansion_centered_and_scaled() -> None:
    crop = expanded_square_crop((100, 200, 200, 300), 1000, 800)
    assert crop == CropBox((100, 200, 200, 300), (90, 190, 210, 310), 120, 120)


def test_expansion_clips_all_four_edges() -> None:
    assert expanded_square_crop((0, 100, 10, 110), 100, 100).expanded_box[0] == 0
    assert expanded_square_crop((90, 100, 100, 110), 100, 120).expanded_box[2] == 100
    assert expanded_square_crop((100, 0, 110, 10), 120, 100).expanded_box[1] == 0
    assert expanded_square_crop((100, 90, 110, 100), 120, 100).expanded_box[3] == 100


def test_empty_label_file() -> None:
    assert parse_yolo_rows([]) == []
    assert parse_yolo_rows(["", "  "]) == []


def test_manifest_json_tsv_agree() -> None:
    row = DetectorRow(0, 3, (0.5, 0.5, 0.2, 0.2), 0.9)
    crop = expanded_square_crop((40, 40, 60, 60), 100, 100)
    record = crop_record("page-a", row, crop, "crops/0.jpg")
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        write_manifest(directory, [record])
        data = json.loads((directory / "manifest.json").read_text())
        with (directory / "manifest.tsv").open(newline="") as stream:
            tsv = list(csv.DictReader(stream, delimiter="\t"))
        assert data == {"page_id": "page-a", "crops": [record]}
        assert tsv[0]["box_id"] == str(record["box_id"])
        assert tsv[0]["normalized_box"] == "0.5 0.5 0.2 0.2"
        assert tsv[0]["pixel_box"] == "40 40 60 60"
        assert tsv[0]["confidence"] == "0.9"


def test_manifest_conflict_refused() -> None:
    row = DetectorRow(0, 0, (0.5, 0.5, 0.2, 0.2), None)
    crop = expanded_square_crop((40, 40, 60, 60), 100, 100)
    record = crop_record("page-a", row, crop, "a.jpg")
    conflict = crop_record("page-b", row, crop, "b.jpg")
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        write_manifest(directory, [record])
        try:
            write_manifest(directory, [conflict])
        except FileExistsError:
            pass
        else:
            raise AssertionError("expected conflicting manifest refusal")

