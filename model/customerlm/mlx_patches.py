"""
Runtime safety & algorithm patches for upstream mlx-vlm (survives `uv sync` cleanly).

1. MRoPE Cache Safety (`qwen2_5_vl` and `qwen3_vl`):
   Clears stale cached `self._position_ids` / `self._rope_deltas` whenever `cache is None`
   (during SFT/DPO/GRPO training steps and uncached prefills) or on fresh offset-0 prefills
   whose sequence length changed — preventing broadcast shape errors and silent RoPE corruption
   across mixed multimodal + text-only batches.

2. Soft Preference Learning (`SPL-DPO` & `SPL-DPOP` — Slocum et al., MIT, arXiv:2511.08594):
   Extends `mlx_vlm`'s DPO objective with decoupled sequence-entropy weight `alpha` and
   reference cross-entropy weight `beta`:
       L_SPL = -log sigmoid( alpha * (log pi(y_w) - log pi(y_l))
                             - beta * (log pi_ref(y_w) - log pi_ref(y_l)) )
   Eliminates vanilla DPO's p^(1/beta) majority amplification & variance collapse (sigma_r)
   while keeping fluent reference anchoring (beta/alpha in [0.6, 0.8]).
"""

from __future__ import annotations

import os
from typing import Any

_PATCHED = False


def _patch_mrope_language_module(mod: Any) -> None:
    lang_cls = getattr(mod, "LanguageModel", None)
    if lang_cls is None or getattr(lang_cls, "_customerlm_mrope_patched", False):
        return
    orig_call = lang_cls.__call__

    def _safe_call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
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
                seq_len = (
                    inputs.shape[1]
                    if hasattr(inputs, "shape") and len(inputs.shape) >= 2
                    else None
                )
                if (
                    getattr(self, "_position_ids", None) is not None
                    and seq_len is not None
                    and self._position_ids.shape[-1] != seq_len
                ):
                    self._position_ids = None
                    self._rope_deltas = None
        return orig_call(
            self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
        )

    lang_cls.__call__ = _safe_call
    lang_cls._customerlm_mrope_patched = True


def _patch_spl_dpo() -> None:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.trainer.losses import preference as pref_losses
        from mlx_vlm.trainer.vlm.dpo import config as dpo_cfg_mod
        from mlx_vlm.trainer.vlm.preference import loss as vlm_pref_loss
    except Exception:
        return

    if getattr(pref_losses, "_customerlm_spl_patched", False):
        return

    orig_dpo_objective = pref_losses.dpo_objective

    def spl_dpo_objective(
        policy_chosen: mx.array,
        policy_rejected: mx.array,
        reference_chosen: mx.array,
        reference_rejected: mx.array,
        *,
        beta: float = 0.1,
        loss_type: str = "sigmoid",
        delta: float = 50.0,
        spl_alpha: float | None = None,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        if loss_type not in {"spl", "spl_dpop"}:
            return orig_dpo_objective(
                policy_chosen,
                policy_rejected,
                reference_chosen,
                reference_rejected,
                beta=beta,
                loss_type=loss_type,
                delta=delta,
            )

        if beta <= 0:
            raise ValueError("SPL-DPO beta must be greater than zero.")
        alpha = (
            float(spl_alpha)
            if spl_alpha is not None
            else float(os.environ.get("CUSTOMERLM_SPL_ALPHA", "1.0"))
        )
        if alpha <= 0:
            raise ValueError("SPL-DPO alpha must be greater than zero.")

        # Slocum et al. (MIT, arXiv:2511.08594) Equation (5):
        # Decouples sequence entropy (alpha) from reference cross-entropy (beta).
        # Optimal policy: pi*(y|x) proportional to pi_ref(y|x)^(beta/alpha) * p(y|x)^(1/alpha).
        pol_diff = policy_chosen - policy_rejected
        ref_diff = reference_chosen - reference_rejected
        spl_logits = alpha * pol_diff - beta * ref_diff

        if loss_type == "spl_dpop":
            # Gentle DPOP floor prevents chosen sequence log-prob from drifting down
            dpop_scale = min(delta, 1.0) if delta == 50.0 else delta
            penalty = mx.maximum(
                mx.zeros_like(policy_chosen), reference_chosen - policy_chosen
            )
            losses = -nn.log_sigmoid(spl_logits - beta * dpop_scale * penalty)
        else:
            losses = -nn.log_sigmoid(spl_logits)

        # Optional RPO (Pang et al., NeurIPS 2024) NLL regularizer keeps human-text PPL anchored low
        nll_weight = float(os.environ.get("CUSTOMERLM_SPL_NLL_WEIGHT", "0.0"))
        if nll_weight > 0.0:
            losses = losses + nll_weight * (-policy_chosen / 50.0)

        chosen_reward = alpha * policy_chosen - beta * reference_chosen
        rejected_reward = alpha * policy_rejected - beta * reference_rejected
        pairs = mx.array(losses.size, dtype=mx.int32)
        return losses, {
            "weight": pairs,
            "num_pairs": pairs,
            "reward_accuracy": mx.mean(
                (chosen_reward > rejected_reward).astype(mx.float32)
            ),
            "reward_margin": mx.mean(chosen_reward - rejected_reward),
            "chosen_reward": mx.mean(chosen_reward),
            "rejected_reward": mx.mean(rejected_reward),
            "chosen_logps": mx.mean(policy_chosen),
            "rejected_logps": mx.mean(policy_rejected),
        }

    pref_losses.dpo_objective = spl_dpo_objective
    vlm_pref_loss.dpo_objective = spl_dpo_objective
    pref_losses._customerlm_spl_patched = True

    # Extend DPOTrainConfig.validate to accept "spl" and "spl_dpop"
    cfg_cls = dpo_cfg_mod.DPOTrainConfig
    if not getattr(cfg_cls, "_customerlm_spl_validated", False):
        def _validate_with_spl(self) -> None:
            super(cfg_cls, self).validate()
            if self.beta <= 0:
                raise ValueError("DPO beta must be greater than zero.")
            if self.loss_type not in {"sigmoid", "hinge", "ipo", "dpop", "spl", "spl_dpop"}:
                raise ValueError(
                    "DPO loss_type must be sigmoid, hinge, ipo, dpop, spl, or spl_dpop."
                )
            if self.delta < 0:
                raise ValueError("DPO delta must be nonnegative.")

        cfg_cls.validate = _validate_with_spl
        cfg_cls._customerlm_spl_validated = True


def apply_mlx_vlm_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    for mod_name in (
        "mlx_vlm.models.qwen2_5_vl.language",
        "mlx_vlm.models.qwen3_vl.language",
    ):
        try:
            mod = __import__(mod_name, fromlist=["LanguageModel"])
            _patch_mrope_language_module(mod)
        except Exception:
            pass
    _patch_spl_dpo()
    _PATCHED = True
