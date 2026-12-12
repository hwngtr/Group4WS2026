"""Unit tests for Week 2 edit-distance and similarity functions."""

from __future__ import annotations

import unittest

from nom_ocr_alt.distances import (
    character_error_rate,
    hamming_distance,
    lcs_distance,
    lcs_length,
    lcs_similarity,
    levenshtein_distance,
    normalized_edit_similarity,
    osa_damerau_levenshtein_distance,
)


class TestDistances(unittest.TestCase):
    def test_hamming(self) -> None:
        self.assertEqual(hamming_distance("Nôm", "Nơm"), 1)
        self.assertEqual(hamming_distance("abc", "abc"), 0)
        with self.assertRaises(ValueError):
            hamming_distance("ab", "abc")

    def test_levenshtein(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("ab", "ba"), 2)

    def test_osa_transposition(self) -> None:
        self.assertEqual(osa_damerau_levenshtein_distance("ab", "ba"), 1)
        self.assertEqual(osa_damerau_levenshtein_distance("ca", "abc"), 3)  # OSA restricts overlapping edits

    def test_lcs(self) -> None:
        self.assertEqual(lcs_length("ABCBDAB", "BDCABA"), 4)
        self.assertEqual(lcs_distance("ABCBDAB", "BDCABA"), 5)
        self.assertAlmostEqual(lcs_similarity("ab", "ab"), 1.0)
        self.assertAlmostEqual(lcs_similarity("", ""), 1.0)

    def test_normalized_and_cer(self) -> None:
        self.assertAlmostEqual(normalized_edit_similarity("", ""), 1.0)
        self.assertAlmostEqual(normalized_edit_similarity("abcd", "abXd"), 0.75)
        self.assertAlmostEqual(character_error_rate("abcd", "abXd"), 0.25)


if __name__ == "__main__":
    unittest.main()
