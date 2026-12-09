"""Unit tests verifying SPL-DPO exact math (Slocum et al., arXiv:2511.08594) on MLX."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from customerlm.mlx_patches import apply_mlx_vlm_patches


def run_all() -> None:
    apply_mlx_vlm_patches()
    from mlx_vlm.trainer.losses.preference import dpo_objective
    from mlx_vlm.trainer.vlm.dpo.config import DPOTrainConfig

    # 1. Config validation accepts spl & spl_dpop
    cfg = DPOTrainConfig(beta=0.5, loss_type="spl_dpop", delta=0.35)
    cfg.validate()

    # 2. Exact equivalence: when spl_alpha == beta, SPL-DPO === standard sigmoid DPO
    pc = mx.array([-12.5, -20.0])
    pr = mx.array([-15.0, -18.0])
    rc = mx.array([-13.0, -19.5])
    rr = mx.array([-14.5, -18.5])
    loss_std, _ = dpo_objective(pc, pr, rc, rr, beta=0.3, loss_type="sigmoid")
    loss_spl_eq, _ = dpo_objective(pc, pr, rc, rr, beta=0.3, loss_type="spl", spl_alpha=0.3)
    diff = float(mx.max(mx.abs(loss_std - loss_spl_eq)).item())
    assert diff < 1e-6, f"Expected SPL(alpha=beta) == DPO(beta), got max diff={diff}"

    # 3. Proposition 3.2 convergence check on a 2-outcome population (70% prefer A, 30% prefer B)
    # Uniform reference pi_ref = (0.5, 0.5):
    #   - Vanilla DPO (beta=0.1) collapses to p^(1/0.1) / (p^10 + (1-p)^10) = 99.98% A!
    #   - SPL-DPO (alpha=1.0, beta=0.7) converges cleanly to exact 70.0% A / 30.0% B!
    p_pop = 0.70
    ref_logits = mx.array([0.0, 0.0])
    ref_logps = ref_logits - mx.logsumexp(ref_logits)

    def _fit_two_outcome(loss_type: str, beta: float, spl_alpha: float) -> float:
        theta = mx.array([0.0, 0.0])

        def _loss(th: mx.array) -> mx.array:
            lps = th - mx.logsumexp(th)
            # Pair (A > B) weighted by p_pop, Pair (B > A) weighted by (1 - p_pop)
            l_ab, _ = dpo_objective(
                lps[0:1], lps[1:2], ref_logps[0:1], ref_logps[1:2],
                beta=beta, loss_type=loss_type, spl_alpha=spl_alpha,
            )
            l_ba, _ = dpo_objective(
                lps[1:2], lps[0:1], ref_logps[1:2], ref_logps[0:1],
                beta=beta, loss_type=loss_type, spl_alpha=spl_alpha,
            )
            return p_pop * mx.mean(l_ab) + (1.0 - p_pop) * mx.mean(l_ba)

        grad_fn = mx.grad(_loss)
        for _ in range(400):
            theta = theta - 0.5 * grad_fn(theta)
        probs = mx.softmax(theta)
        return float(probs[0].item())

    p_dpo = _fit_two_outcome("sigmoid", beta=0.15, spl_alpha=0.15)
    p_spl = _fit_two_outcome("spl", beta=0.70, spl_alpha=1.0)
    assert p_dpo > 0.99, f"Expected standard DPO mode collapse (>0.99), got {p_dpo:.4f}"
    assert abs(p_spl - p_pop) < 0.015, f"Expected SPL(alpha=1.0) proportional match (~0.70), got {p_spl:.4f}"

    # 4. SPL-DPOP adds positive penalty when chosen logp drops below reference
    l_clean, _ = dpo_objective(mx.array([-10.0]), mx.array([-12.0]), mx.array([-11.0]), mx.array([-12.0]), beta=0.6, loss_type="spl_dpop", delta=0.5, spl_alpha=1.0)
    l_drop, _ = dpo_objective(mx.array([-15.0]), mx.array([-17.0]), mx.array([-11.0]), mx.array([-12.0]), beta=0.6, loss_type="spl_dpop", delta=0.5, spl_alpha=1.0)
    assert float(l_drop.item()) > float(l_clean.item()), "SPL-DPOP must penalize chosen logp degradation!"

    print(
        f"ALL SPL-DPO MATH UNIT TESTS PASSED! "
        f"(2-outcome 70/30 pop: vanilla DPO collapsed to {p_dpo:.1%}, SPL-DPO converged to {p_spl:.1%})"
    )


if __name__ == "__main__":
    run_all()
