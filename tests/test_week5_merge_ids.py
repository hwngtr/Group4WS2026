import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from week05_recognition import week5_merge_ids
from week05_recognition.week5_merge_ids import build_merged_rows, main, yibai_path_for_level


class Week5MergeIdsTests(unittest.TestCase):
    def test_level_two_is_the_course_default_source(self):
        self.assertEqual(yibai_path_for_level(2).name, "ids_lv2.txt")

    def test_cjkvi_wins_on_overlap_and_yibai_level_two_fills_missing_characters(self):
        cjkvi = {
            "甲": {"codepoint": "U+7532", "ids": ["⿻甲乙"]},
        }
        yibai_level_two = {
            "甲": {"primary": ["⿰木甲"], "alternatives": ["⿱甲木"]},
            "乙": {"primary": ["⿰口乙"], "alternatives": []},
        }

        result = build_merged_rows(cjkvi, yibai_level_two)

        self.assertEqual(result.rows, [
            ["U+4E59", "乙", "⿰口乙"],
            ["U+7532", "甲", "⿻甲乙"],
        ])
        self.assertEqual(result.overlap, 1)
        self.assertEqual(result.yibai_missing_from_cjkvi, 1)
        self.assertEqual(result.yibai_records_written, 1)
        self.assertEqual(result.conflicts[0][0], "甲")
        self.assertIn("CJKVI retained", result.conflicts[0][3])

    def test_cli_defaults_to_level_two_and_writes_only_to_requested_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            yibai_dir = root / "yibai"
            yibai_dir.mkdir()
            yibai_path = yibai_dir / "ids_lv2.txt"
            yibai_path.write_text(
                "甲\t⿰木甲;⿱甲木\t⿻木甲\n"
                "乙\t⿰口乙\t\n",
                encoding="utf-8",
            )
            cjkvi_path = root / "cjkvi.tsv"
            cjkvi_path.write_text("U+7532\t甲\t⿻甲乙\n", encoding="utf-8")
            output_dir = root / "output"
            with patch.object(week5_merge_ids, "YIBAI_DIR", yibai_dir), patch.object(
                week5_merge_ids, "CJKVI_FILE", cjkvi_path
            ), contextlib.redirect_stdout(io.StringIO()):
                main(["--output-dir", str(output_dir)])
            report = json.loads((output_dir / "merge_report.json").read_text())
            self.assertEqual(report["yibai_level"], 2)
            self.assertTrue(report["yibai_source"].endswith("ids_lv2.txt"))
            self.assertEqual(report["yibai_unique_characters"], 2)
            self.assertEqual(report["merged_records_written"], 2)
            self.assertEqual(
                report["outputs"]["merged"], str(output_dir / "ids_merged.tsv")
            )

    def test_level_two_alternatives_are_retained_for_fallback_records(self):
        result = build_merged_rows(
            {},
            {"𰚷": {
                "primary": ["⿱⿸己十一"],
                "alternatives": ["⿳一⿸厂丿一"],
            }},
        )

        self.assertEqual(result.rows[0][2:], ["⿱⿸己十一", "⿳一⿸厂丿一"])


if __name__ == "__main__":
    unittest.main()
