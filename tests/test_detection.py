from __future__ import annotations

"""Tests for the detection geometry and label conversion helpers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nom_ocr_alt.detection import (
    collapse_class_lines,
    convert_label_lines,
    iou_xyxy,
    nakagawa_relative_image,
    pixel_box_to_yolo,
)


class DetectionTest(unittest.TestCase):
    """Behavior tests for pixel box conversion and IoU."""

    def test_pixel_box_to_yolo(self) -> None:
        result = pixel_box_to_yolo(120, 200, 280, 500, 800, 1000)
        expected = (0.25, 0.35, 0.2, 0.3)
        for actual, wanted in zip(result, expected):
            self.assertAlmostEqual(actual, wanted)

    def test_convert_label_lines(self) -> None:
        result = convert_label_lines(["\u7d93 120.0 200.0 280.0 500.0", ""], 800, 1000)
        self.assertEqual(result, ["0 0.250000 0.350000 0.200000 0.300000"])

    def test_degenerate_box_raises(self) -> None:
        with self.assertRaises(ValueError):
            pixel_box_to_yolo(280, 200, 280, 500, 800, 1000)

    def test_out_of_bounds_box_raises(self) -> None:
        with self.assertRaises(ValueError):
            pixel_box_to_yolo(120, 200, 801, 500, 800, 1000)

    def test_malformed_row_raises(self) -> None:
        with self.assertRaises(ValueError):
            convert_label_lines(["\u7d93 120.0 200.0"], 800, 1000)

    def test_iou_identical_boxes(self) -> None:
        self.assertEqual(iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_iou_disjoint_boxes(self) -> None:
        self.assertEqual(iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_collapse_class_lines(self) -> None:
        result = collapse_class_lines(["13030 0.095000 0.583009 0.030000 0.050584", ""])
        self.assertEqual(result, ["0 0.095000 0.583009 0.030000 0.050584"])

    def test_collapse_rejects_short_row(self) -> None:
        with self.assertRaises(ValueError):
            collapse_class_lines(["13030 0.095000 0.583009"])

    def test_nakagawa_relative_image(self) -> None:
        self.assertEqual(
            nakagawa_relative_image("yolo_data\\images\\nlvnpf-0991-01-047.jpg"),
            "nlvnpf-0991-01-047.jpg",
        )
        self.assertEqual(nakagawa_relative_image("images/foo.jpg"), "foo.jpg")
        self.assertEqual(nakagawa_relative_image("plain.jpg"), "plain.jpg")

    def test_iou_overlapping_boxes(self) -> None:
        result = iou_xyxy((100, 100, 150, 150), (120, 120, 170, 170))
        self.assertAlmostEqual(result, 900 / 4100, places=6)


if __name__ == "__main__":
    unittest.main()
