"""Unit tests verifying every mathematical metric in HumanSim-Bench before running models."""

from __future__ import annotations

import numpy as np

from benchmark.metrics import (
    distribution_js_distance,
    flesch_kincaid_grade,
    human_llm_ece,
    inter_vs_intra_user_ratio,
    levenshtein_distance,
    linguistic_audit,
    normalized_levenshtein_similarity,
    order_consistent_accuracy,
    ppi_plus_plus_estimate,
    time_weighted_lcs,
    transition_js_distance,
    variance_ratio,
    vendi_score,
)


def run_all() -> None:
    # 1. Clickstream metrics
    assert levenshtein_distance(["search", "click", "abandon"], ["search", "back", "abandon"]) == 1
    assert normalized_levenshtein_similarity(["a", "b"], ["a", "b"]) == 1.0
    assert time_weighted_lcs([("search", 3.0), ("click", 5.0)], [("search", 3.0), ("click", 5.0)]) == 1.0
    tw_mismatch = time_weighted_lcs([("search", 1.0), ("click", 1.0)], [("search", 40.0), ("click", 40.0)])
    assert 0.0 < tw_mismatch < 0.5, f"Expected dwell penalty, got {tw_mismatch}"
    assert transition_js_distance([["a", "b", "c"]], [["a", "b", "c"]]) == 0.0
    assert transition_js_distance([["a", "b"]], [["x", "y"]]) > 0.7
    assert distribution_js_distance({"search": 0.4, "abandon": 0.6}, {"search": 0.4, "abandon": 0.6}) == 0.0

    # 2. Eigenvalue Vendi Score
    vs_collapsed = vendi_score(["same text here"] * 5)
    assert abs(vs_collapsed - 1.0) < 1e-3, f"Expected Vendi=1.0 on collapse, got {vs_collapsed}"
    vs_diverse = vendi_score([
        "Where is the cancel button? I feel trapped.",
        "Workspace slug sounds like coding stuff, skipping it.",
        "Phone screen cuts off Save behind the bottom bar.",
        "I typed my email twice already, annoying.",
    ])
    assert vs_diverse > 3.2, f"Expected high Vendi > 3.2, got {vs_diverse}"

    # 3. Inter vs. Intra User Distance (OmniBehavior)
    hom = inter_vs_intra_user_ratio({
        "hurried_phone": [
            "Ugh bottom bar blocks save on my phone, skipping",
            "Bottom bar covers the save button on my phone again",
        ],
        "cautious_laptop": [
            "Wait is this charging $468 upfront? Where is monthly pricing?",
            "Hold on why does it say $468 annual? Show me monthly pricing.",
        ],
    })
    assert hom["ratio"] > 1.2, f"Expected inter/intra > 1.2, got {hom}"

    # 4. Variance Ratio
    assert variance_ratio([3.0, 3.2, 3.1, 3.0], [1.0, 5.0, 2.0, 6.0]) < 0.1

    # 5. Readability & Linguistic Audit
    fk_simple = flesch_kincaid_grade("Did that save? I clicked it twice and nothing moved.")
    fk_dense = flesch_kincaid_grade(
        "The architectural implementation of multi-tenant authentication mechanisms necessitates comprehensive configuration."
    )
    assert fk_simple < 6.0 and fk_dense > 14.0, f"Unexpected FK: simple={fk_simple}, dense={fk_dense}"
    la = linguistic_audit([
        "Wait, did I miss a box? Nothing moved.",
        "While the UI is generally intuitive, the CTA modal needs clearer visual hierarchy.",
    ])
    assert la["ux_jargon_rate"] == 0.5
    assert la["assistant_axis_rate"] == 0.5
    assert la["attribution_split"]["self_blame_pct"] == 50.0

    # 6. Order-Consistent Accuracy (WiserUI-Bench CA)
    ca_biased = order_consistent_accuracy([
        {"true_winner": "A", "pick_when_ab": "B", "pick_when_ba": "A", "raw_slot_ab": "SECOND", "raw_slot_ba": "SECOND"},
        {"true_winner": "B", "pick_when_ab": "B", "pick_when_ba": "A", "raw_slot_ab": "SECOND", "raw_slot_ba": "SECOND"},
    ])
    assert ca_biased["consistent_accuracy"] == 0.0
    assert ca_biased["order_flip_rate"] == 1.0
    assert ca_biased["second_position_preference_rate"] == 1.0

    # 7. Human-LLM ECE
    ece = human_llm_ece([1, 1, 0, 0], [1, 1, 1, 1], ["easy", "easy", "hard", "hard"])
    assert abs(ece - 50.0) < 1e-6, f"Expected ECE=50.0, got {ece}"

    # 8. PPI++ Unbiasedness, CI Reduction, ESS, Coverage & Operational Gates
    rng = np.random.default_rng(42)
    n, N = 20, 500
    # Monte Carlo coverage & unbiasedness check across 200 independent draws (true mean = 0.50, bias = +0.25)
    covered = 0
    ppi_means = []
    ess_vals = []
    width_reds = []
    last_ppi = None
    for _ in range(200):
        true_latent_h = rng.normal(0.50, 0.20, size=n)
        y_h = true_latent_h + rng.normal(0.0, 0.05, size=n)
        f_h = true_latent_h + 0.25 + rng.normal(0.0, 0.06, size=n)
        f_s = rng.normal(0.50, 0.20, size=N) + 0.25 + rng.normal(0.0, 0.06, size=N)
        ppi = ppi_plus_plus_estimate(y_h, f_h, f_s)
        last_ppi = ppi
        ppi_means.append(ppi["ppi_mean"])
        ess_vals.append(ppi["ess_empirical"])
        width_reds.append(ppi["ci_width_reduction_pct"])
        if ppi["ppi_ci"][0] <= 0.50 <= ppi["ppi_ci"][1]:
            covered += 1

    coverage = covered / 200.0
    mean_est = float(np.mean(ppi_means))
    assert 0.90 <= coverage <= 0.99, f"Expected ~95% CI coverage, got {coverage:.3f}"
    assert abs(mean_est - 0.50) < 0.015, f"Expected unbiased mean ~0.50, got {mean_est:.4f}"
    assert float(np.mean(ess_vals)) > 45.0, f"Expected mean ESS > 45 from n=20, got {np.mean(ess_vals):.1f}"
    assert float(np.mean(width_reds)) > 35.0, f"Expected CI width reduction > 35%, got {np.mean(width_reds):.1f}%"
    assert last_ppi is not None
    assert last_ppi["paired_rho"] > 0.80
    assert last_ppi["operational_gate"] == "TRUST_WITH_PPI++"
    assert abs(last_ppi["raw_synthetic_bias"] - 0.25) < 0.08

    # Verify MNAR dropout gate forces WALK_AWAY
    ppi_mnar = ppi_plus_plus_estimate(y_h, f_h, f_s, unlogged_dropouts=3)
    assert ppi_mnar["operational_gate"] == "WALK_AWAY"

    # Verify uncorrelated noise safely falls back to WALK_AWAY & small lambda across 50 draws
    noise_lams = []
    for _ in range(50):
        f_noise = rng.normal(0.8, 0.20, size=n)
        ppi_noise = ppi_plus_plus_estimate(y_h, f_noise, f_s)
        noise_lams.append(ppi_noise["lambda_hat"])
    assert abs(float(np.mean(noise_lams))) < 0.15, f"Expected mean lambda ~ 0 on noise, got {np.mean(noise_lams):.3f}"
    # Deterministic zero-correlation check
    f_orth = np.linspace(0.0, 1.0, n)
    f_orth = f_orth - (np.cov(y_h, f_orth, ddof=1)[0, 1] / np.var(y_h, ddof=1)) * (y_h - np.mean(y_h))
    ppi_orth = ppi_plus_plus_estimate(y_h, f_orth, f_s)
    assert ppi_orth["operational_gate"] == "WALK_AWAY"
    assert abs(ppi_orth["lambda_hat"]) < 1e-3

    # 9. Verify friction & frustration stem matching + SUS Q1..Q10 parser
    from benchmark.suite_perturbations import FRICTION_SIGNAL_RE
    from benchmark.suite_telemetry import FRUSTRATION_RE
    from benchmark.suite_variance_cross_surface import _parse_sus_score

    for phrase in (
        "This page is confusing.",
        "I'm confused and overwhelmed.",
        "I don't understand any of these buttons.",
        "The submit button isn't clickable.",
        "Why isn't anything happening?",
    ):
        assert FRICTION_SIGNAL_RE.search(phrase), f"FRICTION_SIGNAL_RE missed: {phrase}"
        assert FRUSTRATION_RE.search(phrase) or "clickable" in phrase, f"FRUSTRATION_RE missed: {phrase}"

    sus_val, sus_ok = _parse_sus_score(
        "Q1: 1\nQ2: 5\nQ3: 1\nQ4: 5\nQ5: 2\nQ6: 4\nQ7: 1\nQ8: 5\nQ9: 1\nQ10: 5"
    )
    assert sus_ok and sus_val == 5.0, f"Unexpected SUS parse: {sus_val}, {sus_ok}"
    _, bad_ok = _parse_sus_score("SUS_ITEMS: 1,5,3,4,2,6,7,8,9,10")
    assert not bad_ok, "Out-of-range 1..10 SUS output must not parse as valid!"

    print(
        f"ALL HUMANSIM-BENCH MATH UNIT TESTS PASSED! "
        f"(PPI++ 200-trial coverage={coverage:.1%}, mean_est={mean_est:.4f}, mean_ESS={np.mean(ess_vals):.1f})"
    )


if __name__ == "__main__":
    run_all()
