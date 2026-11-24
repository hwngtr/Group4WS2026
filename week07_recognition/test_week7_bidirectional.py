"""Validate bidirectional decoding with official fixtures."""

import json
import math
from pathlib import Path

import torch

from week7_bidirectional import bidirectional_decode_batch


FIXTURES = Path(
    "/data/projectg4/project-ws2026-week6/"
    "labs/week-07-recognition-3/"
    "bidirectional_decode_fixtures.json"
)


def probabilities(case, prefix):
    key = ",".join(map(str, prefix))
    return case["next_probabilities"][key]


def mock_next_token_logits(crops, prefixes):
    rows = [
        probabilities(case, prefix)
        for case, prefix in zip(crops, prefixes)
    ]

    return torch.tensor(rows, dtype=torch.float64).log()


def mock_teacher_forced_logits(crops, prefixes):
    rows = []

    for case, prefix in zip(crops, prefixes):
        sequence = [
            probabilities(case, prefix[:t + 1])
            for t in range(len(prefix))
        ]
        rows.append(sequence)

    return torch.tensor(rows, dtype=torch.float64).log()


def check_result(case, result):

    expected = case["expected"]

    assert result["best"] == expected["best"]
    assert result["tokens"] == expected["tokens"]

    for direction in ("l2r", "r2l"):

        actual = result[direction]
        target = expected[direction]

        assert actual.tokens == target["tokens"]

        ids = "".join(
            case["vocabulary"][t]
            for t in actual.tokens
        )

        assert ids == target["ids"]

        for name in ("own", "cross", "score"):

            value = getattr(actual, name)

            assert math.isclose(
                value,
                target[name],
                rel_tol=0,
                abs_tol=0.0005,
            ), (
                case["name"],
                direction,
                name,
                value,
                target[name],
            )

    assert result["agreement"] == (
        expected["l2r"]["tokens"]
        == expected["r2l"]["tokens"]
    )


def main():

    cases = json.loads(
        FIXTURES.read_text(encoding="utf-8")
    )

    passed = 0

    for case in cases:

        result = bidirectional_decode_batch(
            mock_next_token_logits,
            mock_teacher_forced_logits,
            [case],
            sos_idx=case["sos_idx"],
            eos_idx=case["eos_idx"],
            max_length=case["max_length"],
            alpha=case["alpha"],
        )[0]

        check_result(case, result)

        if case["name"] == "r2l_max_length":
            assert not result["r2l"].stopped

        print(f"\n{case['name']}: PASSED")

        for direction in ("l2r", "r2l"):

            r = result[direction]

            ids = "".join(
                case["vocabulary"][t]
                for t in r.tokens
            )

            print(f"  {direction.upper()}: {ids}")
            print(f"    Tokens: {r.tokens}")
            print(f"    Own:    {r.own:.4f}")
            print(f"    Cross:  {r.cross:.4f}")
            print(f"    Score:  {r.score:.4f}")

        print(f"  Winner: {result['best']}")
        print(f"  Agreement: {result['agreement']}")

        passed += 1

    print("\n" + "=" * 45)
    print(
        f"BIDIRECTIONAL FIXTURES: "
        f"{passed}/{len(cases)} PASSED"
    )
    print("=" * 45)

    # Additional batch test.
    batch_cases = [
        c for c in cases if c["max_length"] == 6
    ]

    results = bidirectional_decode_batch(
        mock_next_token_logits,
        mock_teacher_forced_logits,
        batch_cases,
        sos_idx=1,
        eos_idx=2,
        max_length=6,
        alpha=1.0,
    )

    for case, result in zip(batch_cases, results):
        check_result(case, result)

    print("BIDIRECTIONAL BATCH: PASSED")


if __name__ == "__main__":
    main()
