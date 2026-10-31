"""Greedy decoding helpers for per-step LitBTTR logits."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def _shape(value: Any) -> tuple[int, ...]:
    """Return array/tensor shape, checking nested Python sequences are rectangular."""
    tensor_shape = getattr(value, "shape", None)
    if tensor_shape is not None:
        return tuple(int(dimension) for dimension in tensor_shape)
    if not isinstance(value, (list, tuple)):
        return ()
    if not value:
        return (0,)
    child_shapes = [_shape(item) for item in value]
    if any(shape != child_shapes[0] for shape in child_shapes[1:]):
        raise ValueError("Logits must have a rectangular shape")
    return (len(value),) + child_shapes[0]


def _argmax_last_axis(logits: Any) -> Any:
    """Argmax over vocabulary using one vectorized tensor operation."""
    argmax = getattr(logits, "argmax", None)
    if argmax is not None:
        try:
            return argmax(dim=-1)
        except TypeError:
            return argmax(axis=-1)
    if not isinstance(logits, (list, tuple)):
        raise TypeError("Logits must be a tensor, array, or nested sequence")
    if logits and not isinstance(logits[0], (list, tuple)):
        return max(range(len(logits)), key=logits.__getitem__)
    return [
        max(range(len(row)), key=row.__getitem__)
        for row in logits
    ]


def _as_list(value: Any) -> Any:
    """Convert tensor/array argmax results to Python integers and lists."""
    tolist = getattr(value, "tolist", None)
    if tolist is not None:
        value = tolist()
    return value


def _validate_decode(vocabulary_size: int, end_token_id: int, max_steps: int | None) -> None:
    if vocabulary_size <= 0:
        raise ValueError("Logits must have at least one vocabulary entry")
    if not isinstance(end_token_id, int) or not 0 <= end_token_id < vocabulary_size:
        raise ValueError("end_token_id must be a valid vocabulary index")
    if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 0):
        raise ValueError("max_steps must be a non-negative integer")


def _truncate_at_end(token_ids: Sequence[int], end_token_id: int) -> list[int]:
    tokens = []
    for value in token_ids:
        token_id = int(value)
        if token_id == end_token_id:
            break
        tokens.append(token_id)
    return tokens


def greedy_decode(
    logits: Any,
    end_token_id: int,
    max_steps: int | None = None,
) -> list[int]:
    """Decode one `[steps, vocabulary]` logit sequence with argmax.

    Return generated token IDs and omit the end token. If no end token appears,
    stop after `max_steps` or after the available logits. Ties select the lowest
    token ID. Decoder-start tokens are inputs to the model and are not emitted.
    Tensor logits use one vectorized argmax to avoid synchronizing once per step.
    """
    dimensions = _shape(logits)
    if len(dimensions) != 2:
        raise ValueError(f"Expected 2D [steps, vocabulary] logits; got {dimensions}")
    steps, vocabulary_size = dimensions
    _validate_decode(vocabulary_size, end_token_id, max_steps)
    limit = steps if max_steps is None else min(steps, max_steps)
    predicted_ids = _as_list(_argmax_last_axis(logits[:limit]))
    return _truncate_at_end(predicted_ids, end_token_id)


def greedy_decode_batch(
    logits: Any,
    end_token_id: int,
    max_steps: int | None = None,
) -> list[list[int]]:
    """Decode `[batch, steps, vocabulary]` logits independently per sample."""
    dimensions = _shape(logits)
    if len(dimensions) != 3:
        raise ValueError(f"Expected 3D [batch, steps, vocabulary] logits; got {dimensions}")
    batch_size, steps, vocabulary_size = dimensions
    _validate_decode(vocabulary_size, end_token_id, max_steps)
    limit = steps if max_steps is None else min(steps, max_steps)
    if hasattr(logits, "argmax"):
        predicted_ids = _as_list(_argmax_last_axis(logits[:, :limit, :]))
    else:
        predicted_ids = [
            _as_list(_argmax_last_axis(sample[:limit]))
            for sample in logits
        ]
    return [
        _truncate_at_end(sample_ids, end_token_id)
        for sample_ids in predicted_ids[:batch_size]
    ]


def greedy_decode_autoregressive(
    next_logits: Callable[[Sequence[int]], Any],
    start_token_id: int,
    end_token_id: int,
    max_steps: int,
) -> list[int]:
    """Greedily decode an autoregressive model one prefix at a time.

    `next_logits(prefix)` returns the next-step vocabulary logits as `[vocab]`
    or `[1, vocab]`. The prefix includes the start token and generated tokens,
    but does not include the end token. Returned tokens omit start and end IDs.
    """
    if not isinstance(start_token_id, int) or start_token_id < 0:
        raise ValueError("start_token_id must be a non-negative integer")
    if not isinstance(end_token_id, int) or end_token_id < 0:
        raise ValueError("end_token_id must be a non-negative integer")
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")

    prefix = [start_token_id]
    generated = []
    for _ in range(max_steps):
        logits = next_logits(tuple(prefix))
        dimensions = _shape(logits)
        if len(dimensions) == 2 and dimensions[0] == 1:
            logits = logits[0]
            dimensions = dimensions[1:]
        if len(dimensions) != 1:
            raise ValueError(
                f"Expected [vocabulary] next-step logits; got {_shape(logits)}"
            )
        vocabulary_size = dimensions[0]
        _validate_decode(vocabulary_size, end_token_id, None)
        if start_token_id >= vocabulary_size:
            raise ValueError("start_token_id must be a valid vocabulary index")
        token_id = int(_as_list(_argmax_last_axis(logits)))
        if token_id == end_token_id:
            break
        generated.append(token_id)
        prefix.append(token_id)
    return generated


def greedy_decode_litbttr(
    model: Any,
    image: Any,
    image_mask: Any,
    start_token_id: int,
    end_token_id: int,
    max_steps: int,
) -> list[int]:
    """Run greedy decoding through the official Green-Wood LitBTTR interface.

    The adapter follows `LitBTTR.bttr.encoder` and `.decoder`: it encodes one
    image once, then passes the growing target prefix to the decoder. Image
    inputs must have shapes `[1, 1, height, width]` and `[1, height, width]`.
    Token IDs come from the checkpoint's matching vocabulary.
    """
    import torch

    image_shape = _shape(image)
    mask_shape = _shape(image_mask)
    if len(image_shape) != 4 or image_shape[:2] != (1, 1):
        raise ValueError("image must have shape [1, 1, height, width]")
    if len(mask_shape) != 3 or mask_shape[0] != 1:
        raise ValueError("image_mask must have shape [1, height, width]")
    if image_shape[2:] != mask_shape[1:]:
        raise ValueError("image and image_mask dimensions must match")
    if not hasattr(model, "bttr"):
        raise TypeError("model must expose the official LitBTTR .bttr module")

    model.eval()
    with torch.no_grad():
        source, source_mask = model.bttr.encoder(image, image_mask)

        def next_logits(prefix: Sequence[int]) -> Any:
            target = torch.tensor(
                [list(prefix)], dtype=torch.long, device=image.device
            )
            output = model.bttr.decoder(source, source_mask, target)
            if len(_shape(output)) != 3 or _shape(output)[0] != 1:
                raise ValueError("LitBTTR decoder must return [1, steps, vocabulary] logits")
            return output[0, -1, :]

        return greedy_decode_autoregressive(
            next_logits,
            start_token_id=start_token_id,
            end_token_id=end_token_id,
            max_steps=max_steps,
        )
