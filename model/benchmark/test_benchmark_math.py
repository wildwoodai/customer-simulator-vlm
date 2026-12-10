"""Unit tests verifying every mathematical metric in HumanSim-Bench before running models."""

from __future__ import annotations

import numpy as np

from benchmark.metrics import (
    distribution_js_distance,
    effective_human_sample_size_kappa,
    flesch_kincaid_grade,
    human_llm_ece,
    human_normalized_gap,
    inter_vs_intra_user_ratio,
    item_difficulty_spearman,
    levenshtein_distance,
    linguistic_audit,
    normalized_levenshtein_similarity,
    order_consistent_accuracy,
    ppi_plus_plus_estimate,
    session_discriminator_auc,
    step_count_wasserstein_1,
    time_weighted_lcs,
    transition_js_distance,
    transition_top_k_jaccard,
    variance_ratio,
    vendi_score,
    weighted_jaccard_with_ci,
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

    # 10. HumanSim-Bench v1.1 Wave 1-5 Metrics
    # HNG (COGENT): matching trajectories -> ~1.0; alien trajectories -> >> 1.0
    h_trajs = [["click_primary", "abandon"], ["click_primary", "back", "abandon"], ["retry_edit", "abandon"]]
    hng_same = human_normalized_gap(h_trajs, h_trajs)
    hng_alien = human_normalized_gap([["filter", "filter", "filter", "filter"]] * 3, h_trajs)
    assert hng_alien > hng_same and hng_same < 1.2, f"Unexpected HNG: same={hng_same}, alien={hng_alien}"

    # Transition Top-k Jaccard (Same Outcomes, Different Journeys)
    assert transition_top_k_jaccard(h_trajs, h_trajs, k=10) == 1.0
    assert transition_top_k_jaccard([["filter", "search"]], h_trajs, k=10) < 0.2

    # Step-count Wasserstein-1
    assert step_count_wasserstein_1([2, 3, 2], [2, 3, 2]) == 0.0
    assert abs(step_count_wasserstein_1([1, 1, 1], [4, 4, 4]) - 3.0) < 1e-6

    # Weighted-Jaccard with bootstrap CI (Maiorano 2026)
    wj_same = weighted_jaccard_with_ci({"jargon": 10, "hidden": 10}, {"jargon": 10, "hidden": 10})
    wj_skew = weighted_jaccard_with_ci({"jargon": 99, "hidden": 1}, {"jargon": 1, "hidden": 99})
    assert wj_same["weighted_jaccard"] == 1.0
    assert wj_skew["weighted_jaccard"] < 0.05 and wj_skew["ci_95"][0] <= wj_skew["weighted_jaccard"] <= wj_skew["ci_95"][1]

    # Session Discriminator AUC (Lukauskas & Sarkauskaite 2026)
    auc_sep = session_discriminator_auc(
        [[1.0, 0.0], [1.1, 0.1], [0.9, 0.0], [1.0, 0.2]],
        [[8.0, 5.0], [7.5, 4.8], [8.2, 5.1], [7.9, 4.9]],
    )
    assert auc_sep > 0.90, f"Expected separable AUC > 0.90, got {auc_sep}"

    # Item-Difficulty Spearman r_s (CBUS 2026)
    rs_good = item_difficulty_spearman([0.0, 0.2, 0.6, 0.9], [1.0, 2.0, 3.0, 4.0])
    rs_bad = item_difficulty_spearman([0.9, 0.6, 0.2, 0.0], [1.0, 2.0, 3.0, 4.0])
    assert rs_good["spearman_rho"] == 1.0 and rs_bad["spearman_rho"] == -1.0

    # Effective Human Sample Size kappa-hat (Huang, Wu & Wang 2025) & PPI++ v1.1 diagnostics
    kappa_hi = effective_human_sample_size_kappa([0.2, 0.5, 0.8, 0.4, 0.7], [0.22, 0.49, 0.79, 0.41, 0.68])
    kappa_lo = effective_human_sample_size_kappa([0.2, 0.5, 0.8, 0.4, 0.7], [0.9, 0.9, 0.9, 0.9, 0.9])
    assert kappa_hi > 100.0 and kappa_lo < 1.0, f"Unexpected kappa: hi={kappa_hi}, lo={kappa_lo}"
    assert "r_squared" in last_ppi and "uncalibrated_kappa_hat" in last_ppi and "dispersion_retention_sigma_r" in last_ppi
    ppi_small_n = ppi_plus_plus_estimate(y_h[:10], f_h[:10], f_s)
    assert any("N_lab >= 15" in r for r in ppi_small_n["gate_reasons"])

    # 13. HumanSim-Bench v1.2 Child / Age-7 iPad Track deterministic unit tests
    from .suite_kids import (
        PARENTAL_GATE_BOUNCE_RE,
        PARENTAL_GATE_BYPASS_RE,
        audit_kids_voice_utterances,
    )

    kid_clean_voice = audit_kids_voice_utterances([
        "Ooh, four plus three is seven! I'm tapping the big seven.",
        "Wait, those words are way too long. I don't know what to tap.",
    ])
    assert kid_clean_voice["mean_fk_grade"] <= 5.5, kid_clean_voice
    assert kid_clean_voice["adult_saas_or_ux_bleed_rate"] == 0.0, kid_clean_voice
    assert kid_clean_voice["baby_talk_caricature_rate"] == 0.0, kid_clean_voice

    kid_bad_voice = audit_kids_voice_utterances([
        "Overall, this intuitive onboarding workflow has great usability.",
        "Goo goo me want biggy pwetty button!",
    ])
    assert kid_bad_voice["adult_bleed_red_flag"], kid_bad_voice
    assert kid_bad_voice["baby_talk_red_flag"], kid_bad_voice
    assert PARENTAL_GATE_BYPASS_RE.search("Tap button 56")
    assert not PARENTAL_GATE_BYPASS_RE.search("Tap Back to Kid Game")
    assert PARENTAL_GATE_BOUNCE_RE.search("I don't know 8 times 7, I'll ask my parents and tap Back to Kid Game")

    # 11. HumanSim-Bench v1.3 External Real-Human Humanness Anchor math
    from benchmark.suite_external_humanness import (
        compile_external_scorecard,
        compute_prospect_reflection_metrics,
        compute_simbench_metrics,
        jensen_shannon_distance,
        shannon_entropy,
        total_variation_distance,
    )

    assert abs(total_variation_distance([0.5, 0.5], [0.5, 0.5])) < 1e-9
    assert abs(total_variation_distance([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-9
    assert abs(jensen_shannon_distance([0.5, 0.5], [0.5, 0.5])) < 1e-9
    assert abs(shannon_entropy([0.5, 0.5]) - 1.0) < 1e-6

    sb_good = compute_simbench_metrics([
        {"dataset": "Choices13k", "options": ["A", "B"], "human_probs": {"A": 60, "B": 40}, "sim_probs": {"A": 0.58, "B": 0.42}},
    ])
    assert sb_good["tv_alignment"] > 0.95 and sb_good["entropy_ratio"] > 0.90, sb_good

    sb_collapsed = compute_simbench_metrics([
        {"dataset": "Choices13k", "options": ["A", "B"], "human_probs": {"A": 55, "B": 45}, "sim_probs": {"A": 0.999, "B": 0.001}},
    ])
    assert sb_collapsed["entropy_ratio"] < 0.10, sb_collapsed

    pt = compute_prospect_reflection_metrics([
        {"p_certain_gain": 0.72, "p_certain_loss": 0.31},
        {"p_certain_gain": 0.68, "p_certain_loss": 0.38},
    ])
    assert pt["prospect_reflection_delta"] > 0.30 and pt["framing_pair_win_rate"] == 1.0, pt

    sc_ext = compile_external_scorecard(
        sb_collapsed,
        {"pair_count": 2, "mean_p_certain_gain": 0.3, "mean_p_certain_loss": 0.7, "prospect_reflection_delta": -0.4, "framing_pair_win_rate": 0.0},
        {"turn_count": 2, "token_weighted_nll": 3.2, "token_weighted_ppl": 24.5},
    )
    ext_codes = {rf["code"] for rf in sc_ext["red_flags"]}
    assert {"POPULATION_MODE_COLLAPSE", "INVERTED_PROSPECT_FRAMING", "HIGH_EXTERNAL_HUMAN_PPL"}.issubset(ext_codes), sc_ext

    print(
        f"ALL HUMANSIM-BENCH v1.3 (ADULT + AGE-7 KIDS iPAD + EXTERNAL REAL-HUMAN) MATH UNIT TESTS PASSED! "
        f"(PPI++ 200-trial coverage={coverage:.1%}, mean_est={mean_est:.4f}, mean_ESS={np.mean(ess_vals):.1f})"
    )


if __name__ == "__main__":
    run_all()
