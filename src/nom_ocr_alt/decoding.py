"""Greedy and bidirectional IDS decoding for Week 7.

Two layers, one set of rules:

* The pure functions (``greedy_decode``, ``greedy_decode_direction``,
  ``sequence_log_prob``, ``bidirectional_greedy_decode``) take a per-prefix
  logits callable. They are what the lab fixtures pin exactly.
* The batched functions (``decode_direction_batch``, ``sequence_log_prob_batch``,
  ``bidirectional_decode_batch``) take tensors and run many crops per forward
  pass on a GPU. They implement the same stop/emit/score rules.

The recognizer itself stays in :mod:`nom_ocr_lab.recognition_runtime`; this module
never loads weights and never calls the checkpoint's built-in search methods.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence

__all__ = [
    "DIRECTIONS",
    "DirectionalResult",
    "bidirectional_decode_batch",
    "bidirectional_greedy_decode",
    "combine_score",
    "decode_direction_batch",
    "deduplicate_sequences",
    "greedy_decode",
    "greedy_decode_direction",
    "ids_candidates",
    "log_softmax",
    "sequence_log_prob",
    "sequence_log_prob_batch",
]

NextLogits = Callable[[list[int]], Sequence[float]]
DIRECTIONS = ("l2r", "r2l")
_OPPOSITE = {"l2r": "r2l", "r2l": "l2r"}


def log_softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable log-softmax of one vocabulary row.

    Args:
        logits: Unnormalized scores, one per vocabulary token.

    Returns:
        Log-probabilities with the same length.

    Raises:
        ValueError: If the row is empty.
    """
    if not logits:
        raise ValueError("next_logits returned no vocabulary values")
    peak = max(logits)
    log_total = peak + math.log(sum(math.exp(value - peak) for value in logits))
    return [value - log_total for value in logits]


def combine_score(own: float, cross: float, length: int, alpha: float = 1.0) -> float:
    """Length-normalized bidirectional score used to pick between directions.

    Args:
        own: Log-probability under the direction that produced the tokens.
        cross: Log-probability under the opposite direction.
        length: Number of emitted IDS tokens.
        alpha: Length penalty exponent.

    Returns:
        ``(own + cross) / max(length, 1) ** alpha``.
    """
    return (own + cross) / max(length, 1) ** alpha


def greedy_decode(
    next_logits: NextLogits, *, sos_idx: int, eos_idx: int, max_length: int
) -> list[int]:
    """Decode one sequence left-to-right, excluding SOS and EOS from the result.

    Args:
        next_logits: Callable returning one logits row for a prefix.
        sos_idx: Start token id.
        eos_idx: Stop token id.
        max_length: Maximum number of decoding steps.

    Returns:
        Emitted IDS token ids.

    Raises:
        ValueError: If ``max_length`` is not positive.
    """
    if max_length < 1:
        raise ValueError("max_length must be positive")
    prefix = [sos_idx]
    emitted: list[int] = []
    for _ in range(max_length):
        row = next_logits(prefix)
        token = max(range(len(row)), key=lambda index: row[index])
        if token == eos_idx:
            break
        emitted.append(token)
        prefix.append(token)
    return emitted


def _start_stop(direction: str, sos_idx: int, eos_idx: int) -> tuple[int, int]:
    if direction == "l2r":
        return sos_idx, eos_idx
    if direction == "r2l":
        return eos_idx, sos_idx
    raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")


@dataclass(frozen=True)
class DirectionalResult:
    """One direction's hypothesis, always stored in natural left-to-right order."""

    direction: str
    tokens: tuple[int, ...]
    own: float
    cross: float
    score: float


def greedy_decode_direction(
    next_logits: NextLogits,
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
) -> tuple[tuple[int, ...], float]:
    """Greedy decoding in one direction.

    ``l2r`` starts from SOS and stops at EOS. ``r2l`` starts from EOS and stops at
    SOS, so it predicts the last IDS token first; its emitted tokens are reversed
    into natural order. ``own`` sums the log-probabilities of every chosen token,
    including the stop token when the model chooses it.

    Args:
        next_logits: Callable returning one logits row for a prefix.
        direction: ``"l2r"`` or ``"r2l"``.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.
        max_length: Maximum number of decoding steps.

    Returns:
        Emitted tokens in natural order and the summed ``own`` log-probability.
    """
    if max_length < 1:
        raise ValueError("max_length must be positive")
    start, stop = _start_stop(direction, sos_idx, eos_idx)
    prefix = [start]
    emitted: list[int] = []
    own = 0.0
    for _ in range(max_length):
        row = log_softmax(next_logits(prefix))
        token = max(range(len(row)), key=lambda index: row[index])
        own += row[token]
        if token == stop:
            break
        emitted.append(token)
        prefix.append(token)
    return tuple(emitted[::-1] if direction == "r2l" else emitted), own


def sequence_log_prob(
    next_logits: NextLogits,
    tokens: Sequence[int],
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
) -> float:
    """Teacher-forced log P(tokens) read in ``direction``, including the stop token.

    ``tokens`` are in natural order. For ``r2l`` they are read backwards. Because
    the decoder is causal, scoring each growing prefix gives the same numbers as
    one teacher-forced forward pass over the whole target.

    Args:
        next_logits: Callable returning one logits row for a prefix.
        tokens: Emitted IDS tokens in natural order.
        direction: Direction the tokens are read in.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.

    Returns:
        Summed log-probability of the sequence plus its stop token.
    """
    start, stop = _start_stop(direction, sos_idx, eos_idx)
    ordered = list(tokens)[::-1] if direction == "r2l" else list(tokens)
    prefix = [start]
    total = 0.0
    for target in ordered + [stop]:
        total += log_softmax(next_logits(prefix))[target]
        prefix.append(target)
    return total


def bidirectional_greedy_decode(
    next_logits: NextLogits,
    *,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
    alpha: float = 1.0,
) -> dict[str, object]:
    """Decode both directions, re-score each with the opposite one, keep the best.

    A tie keeps the left-to-right result, matching the reference notebook.

    Args:
        next_logits: Callable returning one logits row for a prefix.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.
        max_length: Maximum number of decoding steps.
        alpha: Length penalty exponent.

    Returns:
        Mapping with both :class:`DirectionalResult` values, ``best``, and ``tokens``.
    """
    results: dict[str, DirectionalResult] = {}
    for direction in DIRECTIONS:
        tokens, own = greedy_decode_direction(
            next_logits,
            direction=direction,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_length=max_length,
        )
        cross = sequence_log_prob(
            next_logits,
            tokens,
            direction=_OPPOSITE[direction],
            sos_idx=sos_idx,
            eos_idx=eos_idx,
        )
        results[direction] = DirectionalResult(
            direction, tokens, own, cross, combine_score(own, cross, len(tokens), alpha)
        )
    best = max(DIRECTIONS, key=lambda direction: results[direction].score)
    return {"l2r": results["l2r"], "r2l": results["r2l"], "best": best, "tokens": results[best].tokens}


def deduplicate_sequences(
    sequences: Iterable[Sequence[int]],
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Return ordered unique sequences and an index mapping for every input.

    Args:
        sequences: Token sequences in input order.

    Returns:
        The unique sequences in first-appearance order and one index per input.
    """
    unique: list[tuple[int, ...]] = []
    lookup: dict[tuple[int, ...], int] = {}
    mapping = []
    for sequence in sequences:
        key = tuple(sequence)
        mapping.append(lookup.setdefault(key, len(unique)))
        if mapping[-1] == len(unique):
            unique.append(key)
    return unique, mapping


def ids_candidates(ids: str, reverse_mapping: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Return every Unicode candidate for an IDS string, or empty when unmatched.

    Args:
        ids: Composed IDS string.
        reverse_mapping: Expanded IDS to candidate characters.

    Returns:
        Candidates in dictionary order.
    """
    return reverse_mapping.get(ids, ())


def decode_direction_batch(
    step_logits,
    crops,
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
    pad_idx: int,
) -> tuple[list[tuple[int, ...]], list[float]]:
    """Greedy-decode a batch of crops in one direction.

    Args:
        step_logits: ``(crops, prefixes) -> [batch, vocabulary]`` logits.
        crops: Batched preprocessed crop tensor.
        direction: ``"l2r"`` or ``"r2l"``.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.
        max_length: Maximum number of decoding steps.
        pad_idx: Token written after a row has stopped.

    Returns:
        Natural-order tokens per crop and ``own`` log-probability per crop.
    """
    import torch

    if max_length < 1:
        raise ValueError("max_length must be positive")
    start, stop = _start_stop(direction, sos_idx, eos_idx)
    size = crops.shape[0]
    device = crops.device
    prefix = torch.full((size, 1), start, dtype=torch.long, device=device)
    active = torch.ones(size, dtype=torch.bool, device=device)
    own = torch.zeros(size, dtype=torch.float32, device=device)
    emitted: list[list[int]] = [[] for _ in range(size)]
    for _ in range(max_length):
        row = step_logits(crops, prefix)
        logp = torch.log_softmax(row.float(), dim=-1)
        token = logp.argmax(dim=-1)
        own = own + torch.where(active, logp.gather(1, token[:, None]).squeeze(1), torch.zeros_like(own))
        prefix = torch.cat(
            [prefix, torch.where(active, token, torch.full_like(token, pad_idx))[:, None]], dim=1
        )
        for index, chosen in enumerate(token.tolist()):
            if not active[index]:
                continue
            if chosen == stop:
                active[index] = False
            else:
                emitted[index].append(chosen)
        if not bool(active.any()):
            break
    tokens = [tuple(sequence[::-1] if direction == "r2l" else sequence) for sequence in emitted]
    return tokens, own.tolist()


def sequence_log_prob_batch(
    teacher_forced_logits,
    crops,
    sequences: Sequence[Sequence[int]],
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    pad_idx: int,
) -> list[float]:
    """Teacher-forced log P(sequence) for a batch, including the stop token.

    Sequences are right-padded, which is safe because the decoder is causal: a
    position never attends to later padding.

    Args:
        teacher_forced_logits: ``(crops, prefixes) -> [batch, step, vocabulary]``.
        crops: Batched preprocessed crop tensor.
        sequences: Emitted token sequences in natural order.
        direction: Direction the sequence is read in.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.
        pad_idx: Padding token id.

    Returns:
        One summed log-probability per sequence.
    """
    import torch

    start, stop = _start_stop(direction, sos_idx, eos_idx)
    ordered = [list(sequence)[::-1] if direction == "r2l" else list(sequence) for sequence in sequences]
    lengths = torch.tensor([len(sequence) for sequence in ordered], dtype=torch.long, device=crops.device)
    steps = int(lengths.max().item()) + 1 if len(ordered) else 1
    inputs = torch.full((len(ordered), steps), pad_idx, dtype=torch.long, device=crops.device)
    targets = torch.full((len(ordered), steps), pad_idx, dtype=torch.long, device=crops.device)
    for index, sequence in enumerate(ordered):
        if sequence:
            inputs[index, 1 : len(sequence) + 1] = torch.tensor(sequence, dtype=torch.long, device=crops.device)
            targets[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=crops.device)
        inputs[index, 0] = start
        targets[index, len(sequence)] = stop
    logits = teacher_forced_logits(crops, inputs)
    logp = torch.log_softmax(logits.float(), dim=-1)
    gathered = logp.gather(2, targets[:, :, None]).squeeze(2)
    valid = torch.arange(steps, device=crops.device)[None, :] <= lengths[:, None]
    return (gathered * valid).sum(dim=1).tolist()


def bidirectional_decode_batch(
    step_logits,
    teacher_forced_logits,
    crops,
    *,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
    pad_idx: int,
    alpha: float = 1.0,
) -> list[dict[str, object]]:
    """Run both directions on a batch and keep the length-normalized winner.

    Args:
        step_logits: ``(crops, prefixes) -> [batch, vocabulary]``.
        teacher_forced_logits: ``(crops, prefixes) -> [batch, step, vocabulary]``.
        crops: Batched preprocessed crop tensor.
        sos_idx: Start-of-sequence token id.
        eos_idx: End-of-sequence token id.
        max_length: Maximum number of decoding steps.
        pad_idx: Padding token id.
        alpha: Length penalty exponent.

    Returns:
        One mapping per crop with both directions' results and the winner.
    """
    hypotheses: dict[str, list[tuple[int, ...]]] = {}
    owns: dict[str, list[float]] = {}
    for direction in DIRECTIONS:
        hypotheses[direction], owns[direction] = decode_direction_batch(
            step_logits,
            crops,
            direction=direction,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_length=max_length,
            pad_idx=pad_idx,
        )
    crosses = {
        direction: sequence_log_prob_batch(
            teacher_forced_logits,
            crops,
            hypotheses[direction],
            direction=_OPPOSITE[direction],
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
        )
        for direction in DIRECTIONS
    }
    results = []
    for index in range(len(hypotheses["l2r"])):
        directional = {
            direction: DirectionalResult(
                direction,
                hypotheses[direction][index],
                owns[direction][index],
                crosses[direction][index],
                combine_score(owns[direction][index], crosses[direction][index], len(hypotheses[direction][index]), alpha),
            )
            for direction in DIRECTIONS
        }
        best = "r2l" if directional["r2l"].score > directional["l2r"].score else "l2r"
        results.append({"l2r": directional["l2r"], "r2l": directional["r2l"], "best": best})
    return results
