"""Week 7: Greedy autoregressive decoding."""

from dataclasses import dataclass

import torch


@dataclass
class GreedyResult:
    tokens: list[int]
    own: float
    stopped: bool


@torch.no_grad()
def greedy_decode_batch(
    next_token_logits,
    crops,
    *,
    sos_idx,
    eos_idx,
    max_length,
    pad_idx=0,
):
    if max_length < 1:
        raise ValueError("max_length must be positive")

    n = len(crops)

    prefixes = [[sos_idx] for _ in range(n)]
    emitted = [[] for _ in range(n)]
    own = [0.0 for _ in range(n)]
    stopped = [False for _ in range(n)]

    active = list(range(n))

    for step in range(max_length):

        if not active:
            break

        logits = torch.as_tensor(
            next_token_logits(
                [crops[i] for i in active],
                [prefixes[i] for i in active],
            )
        )

        if logits.ndim != 2 or logits.shape[0] != len(active):
            raise ValueError("Expected [batch, vocabulary] logits")

        log_probs = torch.log_softmax(logits, dim=-1)
        values, token_ids = log_probs.max(dim=-1)

        next_active = []

        for i, token, log_prob in zip(
            active, token_ids.tolist(), values.tolist()
        ):
            own[i] += log_prob

            if token == eos_idx:
                stopped[i] = True
                continue

            prefixes[i].append(token)

            if token not in (sos_idx, pad_idx):
                emitted[i].append(token)

            next_active.append(i)

        active = next_active

    return [
        GreedyResult(
            tokens=emitted[i],
            own=own[i],
            stopped=stopped[i],
        )
        for i in range(n)
    ]
