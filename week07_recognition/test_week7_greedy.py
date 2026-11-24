"""Validate greedy decoding using official Week 7 fixtures."""

import json
import math
from pathlib import Path

import torch

from week7_greedy import greedy_decode_batch


FIXTURES = Path(
    "/data/projectg4/project-ws2026-week6/"
    "labs/week-07-recognition-3/"
    "greedy_decode_fixtures.json"
)


def mock_next_token_logits(crops, prefixes):
    rows = []

    for case, prefix in zip(crops, prefixes):
        step = len(prefix) - 1

        assert prefix[0] == case["sos_idx"]
        assert prefix[1:] == case["expected"][:step]

        rows.append(case["logits"][step])

    return torch.tensor(rows, dtype=torch.float64)


def main():
    cases = json.loads(
        FIXTURES.read_text(encoding="utf-8")
    )

    passed = 0

    for case in cases:
        result = greedy_decode_batch(
            mock_next_token_logits,
            [case],
            sos_idx=case["sos_idx"],
            eos_idx=case["eos_idx"],
            max_length=case["max_length"],
        )[0]

        assert result.tokens == case["expected"], (
            case["name"],
            result.tokens,
            case["expected"],
        )

        expected_stop = case["name"] != "max_length"

        assert result.stopped == expected_stop

        expected_own = 0.0

        for row in case["logits"]:
            peak = max(row)
            expected_own -= math.log(
                sum(math.exp(x - peak) for x in row)
            )

        assert math.isclose(
            result.own,
            expected_own,
            abs_tol=1e-9,
        )

        print(f"\n{case['name']}: PASSED")
        print(f"  Expected: {case['expected']}")
        print(f"  Actual:   {result.tokens}")
        print(f"  Own:      {result.own:.6f}")
        print(f"  EOS:      {result.stopped}")

        passed += 1

    print("\n" + "=" * 45)
    print(f"GREEDY FIXTURES: {passed}/{len(cases)} PASSED")
    print("=" * 45)

    # Additional batch test with different stopping steps.
    batch_cases = [
        c for c in cases
        if c["name"] in (
            "immediate_eos",
            "repeated_token",
            "max_length",
        )
    ]

    results = greedy_decode_batch(
        mock_next_token_logits,
        batch_cases,
        sos_idx=1,
        eos_idx=2,
        max_length=3,
    )

    for case, result in zip(batch_cases, results):
        assert result.tokens == case["expected"]
        assert result.stopped == (
            case["name"] != "max_length"
        )

    print("BATCH DECODING: PASSED")


if __name__ == "__main__":
    main()
