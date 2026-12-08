"""
Runtime safety patches for upstream mlx-vlm quirks (survives `uv sync` cleanly).

Fixes Qwen2.5-VL `LanguageModel.__call__` caching stale `self._position_ids` across
variable-length text-only batches when `cache is None` (during SFT/DPO training and
uncached prefills), which otherwise raises:
  ValueError: [broadcast_shapes] Shapes (1,28,L2,128) and (1,1,L1,128) cannot be broadcast.
"""

from __future__ import annotations

_PATCHED = False


def apply_mlx_vlm_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    try:
        from mlx_vlm.models.qwen2_5_vl import language as qwen25_lang
    except Exception:
        return

    orig_call = qwen25_lang.LanguageModel.__call__

    def _safe_call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        # Whenever there is no KV cache (training steps / fresh uncached calls) or a fresh
        # prefill at offset 0 without explicit position_ids, clear stale cached RoPE state.
        if kwargs.get("position_ids") is None:
            if cache is None:
                self._position_ids = None
                self._rope_deltas = None
            elif (
                isinstance(cache, (list, tuple))
                and len(cache) > 0
                and cache[0] is not None
                and getattr(cache[0], "offset", None) == 0
            ):
                # Only clear if cached shape does not match current sequence length
                seq_len = inputs.shape[1] if hasattr(inputs, "shape") and len(inputs.shape) >= 2 else None
                if (
                    self._position_ids is not None
                    and seq_len is not None
                    and self._position_ids.shape[-1] != seq_len
                ):
                    self._position_ids = None
                    self._rope_deltas = None
        return orig_call(self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs)

    qwen25_lang.LanguageModel.__call__ = _safe_call
    _PATCHED = True
