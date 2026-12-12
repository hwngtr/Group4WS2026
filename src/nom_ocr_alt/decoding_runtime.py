"""Encoder-once logits for batched decoding.

``RecognizerRuntime.next_token_logits`` re-runs the whole model for every
decoding step, which is the right path for the Week 7 decoder exercise but pays
the encoder cost once per token. The reference notebook
(``nom-ids@project-2026/evaluate.ipynb``, section 2.1) instead encodes the crop
batch once and calls only the decoder per step. This module exposes that same
optimization behind the identical ``(crops, prefixes) -> logits`` interface, so
the decoder does not change.

The adapter is an optimization, never a second definition of the model: the
caller must verify its logits against :class:`RecognizerRuntime` on real crops
before trusting it, and :func:`verify_against_runtime` does exactly that.
"""

from __future__ import annotations

from nom_ocr_lab.recognition_runtime import RecognizerRuntime

__all__ = ["EncoderCachedLogits", "verify_against_runtime"]


class EncoderCachedLogits:
    """Memoize encoder features for one crop batch and expose decoder logits."""

    def __init__(self, runtime: RecognizerRuntime):
        self.runtime = runtime
        self.model = runtime.backend.model
        self._crops = None
        self._feature = None
        self._mask = None

    def _features(self, crops):
        import torch

        if self._crops is not crops:
            image_mask = torch.zeros(
                (crops.shape[0], crops.shape[2], crops.shape[3]),
                dtype=torch.long,
                device=crops.device,
            )
            with torch.no_grad():
                self._feature, self._mask = self.model.bttr.encoder(crops, image_mask)
            self._crops = crops
        return self._feature, self._mask

    def teacher_forced_logits(self, crops, prefixes):
        """Return ``[batch, step, vocabulary]`` logits for supplied prefixes."""
        import torch

        feature, mask = self._features(crops)
        with torch.no_grad():
            return self.model.bttr.decoder(feature, mask, prefixes)

    def next_token_logits(self, crops, prefixes):
        """Return ``[batch, vocabulary]`` logits for the last prefix position."""
        return self.teacher_forced_logits(crops, prefixes)[:, -1, :]


def verify_against_runtime(
    cached: EncoderCachedLogits,
    runtime: RecognizerRuntime,
    crops,
    prefixes,
    *,
    atol: float = 1e-4,
) -> float:
    """Assert the cached path reproduces the documented runtime exactly.

    Args:
        cached: Encoder-cached adapter to check.
        runtime: Documented runtime, used as the oracle.
        crops: One preprocessed crop batch.
        prefixes: Token-id prefix tensor for those crops.
        atol: Absolute tolerance for the comparison.

    Returns:
        The maximum absolute logit difference, after asserting it is small.

    Raises:
        AssertionError: If the two paths disagree beyond ``atol``.
    """
    import torch

    fast = cached.teacher_forced_logits(crops, prefixes).float()
    slow = runtime.teacher_forced_logits(crops, prefixes).float()
    if fast.shape != slow.shape:
        raise AssertionError(f"shape mismatch: cached {tuple(fast.shape)} vs runtime {tuple(slow.shape)}")
    difference = (fast - slow).abs().max().item()
    if difference > atol:
        raise AssertionError(f"cached logits differ from the runtime by {difference:.3e} > {atol}")
    return difference
