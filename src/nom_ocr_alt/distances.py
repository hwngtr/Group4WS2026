"""Character-level edit distances and sequence similarity metrics (Week 2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def hamming_distance(left: Sequence[T], right: Sequence[T]) -> int:
    """Count positions where two equal-length sequences differ."""
    if len(left) != len(right):
        raise ValueError("Hamming distance requires equal-length sequences")
    return sum(a != b for a, b in zip(left, right))


def levenshtein_distance(left: Sequence[T], right: Sequence[T]) -> int:
    """Minimum single-symbol insertions, deletions, and substitutions."""
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def osa_damerau_levenshtein_distance(left: Sequence[T], right: Sequence[T]) -> int:
    """Optimal String Alignment (restricted Damerau-Levenshtein) distance."""
    m, n = len(left), len(right)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        table[i][0] = i
    for j in range(n + 1):
        table[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = int(left[i - 1] != right[j - 1])
            best = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and left[i - 1] == right[j - 2] and left[i - 2] == right[j - 1]:
                best = min(best, table[i - 2][j - 2] + 1)
            table[i][j] = best
    return table[m][n]


def lcs_length(left: Sequence[T], right: Sequence[T]) -> int:
    """Length of the longest common subsequence."""
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for j, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def lcs_distance(left: Sequence[T], right: Sequence[T]) -> int:
    """Edit distance using insertions and deletions only: |x| + |y| - 2|LCS|."""
    return len(left) + len(right) - 2 * lcs_length(left, right)


def normalized_edit_similarity(
    left: Sequence[T],
    right: Sequence[T],
    distance: Callable[[Sequence[T], Sequence[T]], int] = levenshtein_distance,
) -> float:
    """1 - d(x, y) / max(|x|, |y|), returning 1.0 for two empty sequences."""
    denominator = max(len(left), len(right))
    return 1.0 if denominator == 0 else 1.0 - distance(left, right) / denominator


def lcs_similarity(left: Sequence[T], right: Sequence[T]) -> float:
    """2 * |LCS(x, y)| / (|x| + |y|), returning 1.0 for two empty sequences."""
    denominator = len(left) + len(right)
    return 1.0 if denominator == 0 else 2.0 * lcs_length(left, right) / denominator


def character_error_rate(reference: Sequence[T], hypothesis: Sequence[T]) -> float:
    """CER = Levenshtein(reference, hypothesis) / |reference|."""
    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else float(len(hypothesis))
    return levenshtein_distance(reference, hypothesis) / len(reference)
