"""Week 7 decoder tests: exact fixtures, the reference cross-check, and batching.

The two JSON fixtures are the course handouts, copied unmodified from
``labs/week-07-recognition-3``:

* ``greedy_decode_fixtures.json``    sha256 06cbd4ce1d839348a919b2d7de432a7fd0ba888e3e1f2d3791405b2125b2e4eb
* ``bidirectional_decode_fixtures.json`` sha256 bbe252307eec6e9d2a83fd24a6bc0d8586c2cb1c1a31fee94155b34dbf40d769

The reference implementation in ``nom_ocr_lab.recognition_decoding`` is used as
an oracle on randomized inputs, never as the decoder itself.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import pytest

from nom_ocr_alt.decoding import (
    bidirectional_decode_batch,
    bidirectional_greedy_decode,
    deduplicate_sequences,
    greedy_decode,
    greedy_decode_direction,
    ids_candidates,
    sequence_log_prob,
)

FIXTURES = Path(__file__).parent / "fixtures" / "week07"


def _greedy_fixtures() -> list[dict]:
    return json.loads((FIXTURES / "greedy_decode_fixtures.json").read_text(encoding="utf-8"))


def _bidirectional_fixtures() -> list[dict]:
    return json.loads((FIXTURES / "bidirectional_decode_fixtures.json").read_text(encoding="utf-8"))


def _fixture_logits(fixture: dict):
    table = fixture["next_probabilities"]
    return lambda prefix: [math.log(p) for p in table[",".join(map(str, prefix))]]


def _random_logits(seed: int, vocabulary_size: int = 6):
    cache: dict[tuple[int, ...], list[float]] = {}

    def next_logits(prefix: list[int]) -> list[float]:
        key = tuple(prefix)
        if key not in cache:
            rng = random.Random(f"{seed}:{key}")
            cache[key] = [rng.uniform(-3.0, 3.0) for _ in range(vocabulary_size)]
        return cache[key]

    return next_logits


def test_greedy_fixtures_exact() -> None:
    for fixture in _greedy_fixtures():
        rows = iter(fixture["logits"])
        actual = greedy_decode(
            lambda _prefix: next(rows),
            sos_idx=fixture["sos_idx"],
            eos_idx=fixture["eos_idx"],
            max_length=fixture["max_length"],
        )
        assert actual == fixture["expected"], fixture["name"]


def test_l2r_direction_matches_greedy() -> None:
    for fixture in _greedy_fixtures():
        rows = iter(fixture["logits"])
        tokens, _own = greedy_decode_direction(
            lambda _prefix: next(rows),
            direction="l2r",
            sos_idx=fixture["sos_idx"],
            eos_idx=fixture["eos_idx"],
            max_length=fixture["max_length"],
        )
        assert list(tokens) == fixture["expected"], fixture["name"]


def test_bidirectional_fixtures_exact() -> None:
    fixtures = _bidirectional_fixtures()
    assert {fixture["name"] for fixture in fixtures} == {
        "r2l_wins",
        "l2r_wins",
        "agree_tie_keeps_l2r",
        "r2l_max_length",
    }
    for fixture in fixtures:
        result = bidirectional_greedy_decode(
            _fixture_logits(fixture),
            sos_idx=fixture["sos_idx"],
            eos_idx=fixture["eos_idx"],
            max_length=fixture["max_length"],
            alpha=fixture["alpha"],
        )
        expected = fixture["expected"]
        assert result["best"] == expected["best"], fixture["name"]
        assert list(result["tokens"]) == expected["tokens"], fixture["name"]
        for direction in ("l2r", "r2l"):
            actual = result[direction]
            assert list(actual.tokens) == expected[direction]["tokens"], (fixture["name"], direction)
            for field in ("own", "cross", "score"):
                assert getattr(actual, field) == pytest.approx(expected[direction][field], abs=1e-3), (
                    fixture["name"],
                    direction,
                    field,
                )


def test_r2l_rescoring_reads_tokens_backwards() -> None:
    fixture = _bidirectional_fixtures()[0]
    logits = _fixture_logits(fixture)
    assert sequence_log_prob(logits, [3, 4, 5], direction="r2l", sos_idx=1, eos_idx=2) == pytest.approx(
        math.log(0.8 * 0.8 * 0.9 * 0.9)
    )


def test_deduplication_and_ambiguous_ids() -> None:
    unique, mapping = deduplicate_sequences([[3, 4], [3, 4], [5]])
    assert unique == [(3, 4), (5,)]
    assert mapping == [0, 0, 1]
    assert ids_candidates("⿰月月", {"⿰月月": ("朋", "倗")}) == ("朋", "倗")
    assert ids_candidates("missing", {}) == ()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_matches_course_reference_on_random_inputs(seed: int) -> None:
    from nom_ocr_lab import recognition_decoding as reference

    logits = _random_logits(seed)
    sos_idx, eos_idx, max_length, alpha = 1, 2, 7, 1.0
    assert greedy_decode(logits, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length) == reference.greedy_decode(
        logits, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length
    )
    for direction in ("l2r", "r2l"):
        tokens, own = greedy_decode_direction(
            logits, direction=direction, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length
        )
        expected_tokens, expected_own = reference.greedy_decode_direction(
            logits, direction=direction, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length
        )
        assert tokens == expected_tokens
        assert own == pytest.approx(expected_own)
        assert sequence_log_prob(
            logits, tokens, direction=direction, sos_idx=sos_idx, eos_idx=eos_idx
        ) == pytest.approx(
            reference.sequence_log_prob(logits, tokens, direction=direction, sos_idx=sos_idx, eos_idx=eos_idx)
        )
    actual = bidirectional_greedy_decode(
        logits, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length, alpha=alpha
    )
    expected = reference.bidirectional_greedy_decode(
        logits, sos_idx=sos_idx, eos_idx=eos_idx, max_length=max_length, alpha=alpha
    )
    assert actual["best"] == expected["best"]
    assert actual["tokens"] == expected["tokens"]
    for direction in ("l2r", "r2l"):
        for field in ("own", "cross", "score"):
            assert getattr(actual[direction], field) == pytest.approx(getattr(expected[direction], field))


def _batched_backends(fixture: dict):
    import torch

    table = {key: [math.log(p) for p in row] for key, row in fixture["next_probabilities"].items()}
    vocabulary_size = len(fixture["vocabulary"])

    def row(prefix: tuple[int, ...]) -> list[float]:
        return table[",".join(map(str, prefix))]

    def trimmed(values) -> tuple[int, ...]:
        prefix = [int(value) for value in values]
        # Finished rows keep decoding with PAD appended; their output is unused.
        while prefix and prefix[-1] == 0:
            prefix.pop()
        return tuple(prefix)

    def step_logits(crops, prefixes):
        return torch.tensor(
            [row(trimmed(prefixes[index].tolist())) for index in range(prefixes.shape[0])],
            dtype=torch.float32,
        )

    def teacher_forced_logits(crops, prefixes):
        rows = []
        for index in range(prefixes.shape[0]):
            prefix = list(trimmed(prefixes[index].tolist()))
            rows.append([row(tuple(prefix[: step + 1])) for step in range(len(prefix))])
        steps = prefixes.shape[1]
        output = torch.zeros((prefixes.shape[0], steps, vocabulary_size), dtype=torch.float32)
        for index, prefix_rows in enumerate(rows):
            output[index, : len(prefix_rows)] = torch.tensor(prefix_rows)
        return output

    return step_logits, teacher_forced_logits


@pytest.mark.parametrize("fixture_index", [0, 1, 2, 3])
def test_batched_decoder_matches_pure_decoder(fixture_index: int) -> None:
    import torch

    fixture = _bidirectional_fixtures()[fixture_index]
    step_logits, teacher_forced_logits = _batched_backends(fixture)
    crops = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    actual = bidirectional_decode_batch(
        step_logits,
        teacher_forced_logits,
        crops,
        sos_idx=fixture["sos_idx"],
        eos_idx=fixture["eos_idx"],
        max_length=fixture["max_length"],
        pad_idx=0,
        alpha=fixture["alpha"],
    )[0]
    expected = bidirectional_greedy_decode(
        _fixture_logits(fixture),
        sos_idx=fixture["sos_idx"],
        eos_idx=fixture["eos_idx"],
        max_length=fixture["max_length"],
        alpha=fixture["alpha"],
    )
    assert actual["best"] == expected["best"], fixture["name"]
    for direction in ("l2r", "r2l"):
        assert actual[direction].tokens == expected[direction].tokens, (fixture["name"], direction)
        for field in ("own", "cross", "score"):
            assert getattr(actual[direction], field) == pytest.approx(
                getattr(expected[direction], field), abs=1e-4
            ), (fixture["name"], direction, field)
