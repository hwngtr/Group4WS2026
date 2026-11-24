"""Week 7: bidirectional greedy decoding and cross-scoring."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from week7_greedy import greedy_decode_batch


@dataclass
class DirectionalResult:
    tokens: list[int]
    own: float
    cross: float
    score: float
    stopped: bool


@torch.no_grad()
def cross_score_batch(
    teacher_forced_logits,
    crops,
    sequences,
    *,
    direction,
    sos_idx,
    eos_idx,
):
    if direction == "l2r":
        start, stop = sos_idx, eos_idx
    elif direction == "r2l":
        start, stop = eos_idx, sos_idx
    else:
        raise ValueError("Invalid direction")

    prefixes = []
    targets = []
    groups = defaultdict(list)

    for i, tokens in enumerate(sequences):
        ordered = list(tokens)

        if direction == "r2l":
            ordered.reverse()

        prefixes.append([start] + ordered)
        targets.append(ordered + [stop])

        groups[len(prefixes[-1])].append(i)

    scores = [0.0] * len(crops)

    # Batch sequences of equal length to avoid padding.
    for length, indices in groups.items():

        logits = torch.as_tensor(
            teacher_forced_logits(
                [crops[i] for i in indices],
                [prefixes[i] for i in indices],
            )
        )

        if logits.ndim != 3:
            raise ValueError("Expected [batch, steps, vocabulary]")

        if logits.shape[:2] != (len(indices), length):
            raise ValueError("Unexpected logits shape")

        log_probs = torch.log_softmax(logits, dim=-1)

        target = torch.tensor(
            [targets[i] for i in indices],
            dtype=torch.long,
            device=logits.device,
        )

        selected = log_probs.gather(
            -1, target.unsqueeze(-1)
        ).squeeze(-1)

        for i, values in zip(indices, selected.tolist()):
            scores[i] = sum(values)

    return scores


@torch.no_grad()
def bidirectional_decode_batch(
    next_token_logits,
    teacher_forced_logits,
    crops,
    *,
    sos_idx,
    eos_idx,
    max_length,
    alpha=1.0,
    pad_idx=0,
):
    # 1. Decode left-to-right.
    l2r = greedy_decode_batch(
        next_token_logits,
        crops,
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        max_length=max_length,
        pad_idx=pad_idx,
    )

    # 2. Decode right-to-left.
    r2l = greedy_decode_batch(
        next_token_logits,
        crops,
        sos_idx=eos_idx,
        eos_idx=sos_idx,
        max_length=max_length,
        pad_idx=pad_idx,
    )

    l2r_tokens = [r.tokens for r in l2r]

    # Restore natural IDS order.
    r2l_tokens = [r.tokens[::-1] for r in r2l]

    # 3. Score L2R hypotheses using R2L.
    l2r_cross = cross_score_batch(
        teacher_forced_logits,
        crops,
        l2r_tokens,
        direction="r2l",
        sos_idx=sos_idx,
        eos_idx=eos_idx,
    )

    # 4. Score R2L hypotheses using L2R.
    r2l_cross = cross_score_batch(
        teacher_forced_logits,
        crops,
        r2l_tokens,
        direction="l2r",
        sos_idx=sos_idx,
        eos_idx=eos_idx,
    )

    # 5. Select the better hypothesis.
    results = []

    for i in range(len(crops)):

        left = DirectionalResult(
            tokens=l2r_tokens[i],
            own=l2r[i].own,
            cross=l2r_cross[i],
            score=(l2r[i].own + l2r_cross[i])
                  / max(len(l2r_tokens[i]), 1) ** alpha,
            stopped=l2r[i].stopped,
        )

        right = DirectionalResult(
            tokens=r2l_tokens[i],
            own=r2l[i].own,
            cross=r2l_cross[i],
            score=(r2l[i].own + r2l_cross[i])
                  / max(len(r2l_tokens[i]), 1) ** alpha,
            stopped=r2l[i].stopped,
        )

        best = "l2r" if left.score >= right.score else "r2l"

        results.append({
            "l2r": left,
            "r2l": right,
            "best": best,
            "tokens": left.tokens if best == "l2r"
                      else right.tokens,
            "agreement": left.tokens == right.tokens,
        })

    return results
