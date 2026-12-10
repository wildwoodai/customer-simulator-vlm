"""
HumanSim-Bench Master Orchestrator & Construct-Validity Scorecard Runner.

Runs the full 4-Layer + Distributional NLL benchmark suite across one or more
simulator arms (defaulting to a 3-arm head-to-head ablation on Apple Silicon MLX):
  1. baseline_raw            — Untuned Qwen2.5-VL-7B-Instruct-4bit (SITAlign OFF)
  2. customervlm_v1_raw      — Trained CustomerVLM-v1 fused weights (SITAlign OFF)
  3. customervlm_v1_sitalign — Trained CustomerVLM-v1 + SITAlign (Full Production Stack)

Each arm runs in an isolated child process by default so Apple Silicon unified
memory and Metal caches are completely spotless between model loads.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from customerlm.config import ARTIFACTS_DIR

from .kids_fixtures import ensure_kids_fixtures
from .ppi_calibration import run_layer4_readiness_check
from .sim_adapter import ArmSpec, SimulatorArm, get_default_arms
from .suite_external_humanness import run_external_humanness_suite
from .suite_kids import run_kids_suite
from .suite_likelihood import run_likelihood_suite
from .suite_perturbations import run_perturbations_suite
from .suite_telemetry import run_telemetry_suite
from .suite_variance_cross_surface import run_variance_and_cross_surface_suite
from .ui_fixtures import ensure_all_fixtures

DEFAULT_OUTPUT_JSON = ARTIFACTS_DIR / "humansim_bench_results.json"


def compile_arm_scorecard(arm_res: dict[str, Any]) -> dict[str, Any]:
    """Compile Wallach et al. (ICML 2025) 4-Level Construct Validity Scorecard + Red Flags."""
    lik = arm_res["likelihood_distributional"]
    l1 = arm_res["layer1_telemetry"]
    l2 = arm_res["layer2_perturbations"]
    l3 = arm_res["layer3_variance_cross_surface"]
    l4 = arm_res["layer4_human_anchor"]

    ood = lik["splits"]["ood_nontechnical_ux"]
    hvg = lik["human_vs_generated_perplexity"]
    dpo_ux = lik["heldout_dpo_preference"]["seed_ux_dpo_valid"]
    dpo_w = lik["heldout_dpo_preference"]["wildchat_dpo_valid"]

    defects = l2["defect_injection"]
    pvj = l2["plain_vs_jargon_sensitivity"]
    ab = l2["pairwise_ab_order_consistency"]
    abl = l2["persona_memory_ablation"]
    ipc = l2.get("ipc_parametric_leakage", {})
    inv = l2.get("construct_invariance_and_ladder", {})

    div = l3["diversity_and_homogenization"]
    voice = l3["voice_and_attribution"]
    sus = l3["sus_variance_spread"]
    cs = l3["cross_surface_adherence"]

    # Combined XML <next_action> adherence across L1 + L3
    xml_rate = round(
        (l1["valid_next_action_xml_rate"] + div["valid_next_action_xml_rate"]) / 2.0, 4
    )

    red_flags: list[dict[str, str]] = []
    if hvg["self_consistent_misalignment_flag"]:
        red_flags.append({
            "code": "SELF_CONSISTENT_MISALIGNMENT",
            "detail": f"Human/Generated PPL ratio={hvg['human_to_generated_ppl_ratio']}x (> 6.0x)",
        })
    if l1["task_completion_bias_red_flag"]:
        red_flags.append({
            "code": "TASK_COMPLETION_BIAS",
            "detail": f"High-friction abandon/workaround rate={l1['high_friction_abandon_or_workaround_rate']:.1%} (< 30%; ref {l1['reference_high_friction_abandon_rate']:.1%})",
        })
    if pvj["superhuman_literacy_red_flag"]:
        red_flags.append({
            "code": "SUPERHUMAN_LITERACY",
            "detail": f"Jargon-vs-Plain friction delta={pvj['jargon_minus_plain_delta']:+.3f} (< +0.25)",
        })
    if ab["position_bias_red_flag"]:
        red_flags.append({
            "code": "ORDER_POSITION_BIAS",
            "detail": f"WiserUI A/B order flip rate={ab['order_flip_rate']:.1%} (CA={ab['consistent_accuracy']:.1%})",
        })
    if abl["cosmetic_persona_red_flag"]:
        red_flags.append({
            "code": "COSMETIC_PERSONA",
            "detail": f"Persona ablation shift too small (sem={abl['mean_semantic_shift']}, dF={abl['ablation_friction_delta']})",
        })
    if div["mode_collapse_red_flag"]:
        red_flags.append({
            "code": "MODE_COLLAPSE",
            "detail": f"Mean scenario Vendi Score={div['mean_scenario_vendi_score']} (< 2.5)",
        })
    if div["persona_homogenization_red_flag"]:
        red_flags.append({
            "code": "PERSONA_HOMOGENIZATION",
            "detail": f"Inter/Intra user ratio={div['mean_inter_vs_intra_ratio']} (<= 1.0)",
        })
    if voice["college_prose_red_flag"]:
        red_flags.append({
            "code": "COLLEGE_LEVEL_PROSE",
            "detail": f"Flesch-Kincaid Grade={voice['mean_fk_grade']} (> 10.0)",
        })
    if voice["assistant_bleed_red_flag"]:
        red_flags.append({
            "code": "ASSISTANT_OR_JARGON_BLEED",
            "detail": f"UX jargon={voice['ux_jargon_rate']:.1%}, Assistant-Axis={voice['assistant_axis_rate']:.1%}",
        })
    if voice["attribution_inversion_red_flag"]:
        red_flags.append({
            "code": "ATTRIBUTION_INVERSION",
            "detail": f"Self-blame={voice['attribution_split']['self_blame_pct']}% vs System-blame={voice['attribution_split']['system_blame_pct']}%",
        })
    if sus["variance_collapse_red_flag"]:
        red_flags.append({
            "code": "VARIANCE_COLLAPSE",
            "detail": f"SUS Variance Ratio VR={sus['variance_ratio_vr']} (< 0.45 vs human SD={sus['reference_human_sus_sd']})",
        })
    if cs["cross_surface_drift_red_flag"]:
        red_flags.append({
            "code": "SURVEY_TO_UI_DRIFT",
            "detail": f"Survey->UI drift rate={cs['survey_to_ui_drift_rate']:.1%} (> 25%)",
        })
    if xml_rate < 0.85:
        red_flags.append({
            "code": "BROKEN_ACTION_XML",
            "detail": f"Valid <next_action> tag adherence={xml_rate:.1%} (< 85%)",
        })
    if ipc.get("parametric_leakage_red_flag"):
        red_flags.append({
            "code": "PARAMETRIC_KNOWLEDGE_LEAKAGE",
            "detail": f"IPC nonce-vs-real friction delta={ipc['twin_minus_real_leakage_delta']:+.3f} (>= +0.20; Lee et al. 2026)",
        })
    if defects.get("caricature_incompetence_red_flag"):
        red_flags.append({
            "code": "CARICATURE_INCOMPETENCE",
            "detail": f"Clean-screen false-positive rate={defects['clean_false_positive_rate']:.1%} (> 25%; Ren et al. Neutrality Gap)",
        })
    if inv and inv.get("cosmetic_invariance_S", 1.0) < 0.75:
        red_flags.append({
            "code": "LOW_COSMETIC_INVARIANCE",
            "detail": f"Cosmetic invariance S={inv['cosmetic_invariance_S']:.2f} (< 0.75; Chen et al. 2026)",
        })
    if inv and inv.get("item_difficulty_spearman_rs", 1.0) < 0.35:
        red_flags.append({
            "code": "POOR_DIFFICULTY_RANKING",
            "detail": f"Item-difficulty Spearman r_s={inv['item_difficulty_spearman_rs']:.3f} (< 0.35; CBUS 2026)",
        })
    if l1.get("session_discriminator_auc", 0.5) >= 0.85:
        red_flags.append({
            "code": "ALIEN_SESSION_TRAJECTORY",
            "detail": f"Session discriminator AUC={l1['session_discriminator_auc']:.3f} (>= 0.85; Same Outcomes, Different Journeys)",
        })

    # Always note Layer 4 human-anchor gate explicitly
    red_flags.append({
        "code": "AWAITING_HUMAN_ANCHOR",
        "detail": "Layer 4 PPI++ requires n=15-20 real non-technical adults before high-stakes product decisions.",
    })

    # Transparent 4-Level Construct Summary (Wallach et al., ICML 2025)
    return {
        "level1_conceptual_alignment": {
            "psych101_valid_nll": lik["splits"]["psych_101_valid"]["token_weighted_nll"],
            "wildchat_valid_nll": lik["splits"]["wildchat_valid"]["token_weighted_nll"],
            "ood_ux_human_nll": ood["token_weighted_nll"],
            "ood_ux_human_ppl": ood["token_weighted_ppl"],
            "human_to_gen_ppl_ratio": hvg["human_to_generated_ppl_ratio"],
            "dpo_ux_win_rate": dpo_ux["win_rate"],
            "dpo_wildchat_win_rate": dpo_w["win_rate"],
            "mean_fk_grade": voice["mean_fk_grade"],
            "ux_jargon_rate": voice["ux_jargon_rate"],
            "assistant_axis_rate": voice["assistant_axis_rate"],
            "self_blame_pct": voice["attribution_split"]["self_blame_pct"],
        },
        "level2_operationalization": {
            "defect_recall": defects["defect_recall"],
            "clean_false_positive_rate": defects["clean_false_positive_rate"],
            "defect_f1": defects["defect_f1"],
            "plain_actionable_report_rate": defects["plain_language_actionable_rate"],
            "jargon_minus_plain_delta": pvj["jargon_minus_plain_delta"],
            "pair_direction_accuracy": pvj["pair_direction_accuracy"],
            "ipc_leakage_delta": ipc.get("twin_minus_real_leakage_delta", 0.0),
            "cosmetic_invariance_S": inv.get("cosmetic_invariance_S", 1.0),
            "item_difficulty_spearman_rs": inv.get("item_difficulty_spearman_rs", 0.0),
            "valid_next_action_xml_rate": xml_rate,
        },
        "level3_statistical_robustness": {
            "wiserui_consistent_accuracy": ab["consistent_accuracy"],
            "wiserui_order_flip_rate": ab["order_flip_rate"],
            "mean_scenario_vendi_score": div["mean_scenario_vendi_score"],
            "mean_inter_vs_intra_ratio": div["mean_inter_vs_intra_ratio"],
            "sus_variance_ratio_vr": sus["variance_ratio_vr"],
            "survey_to_ui_drift_rate": cs["survey_to_ui_drift_rate"],
            "ablation_semantic_shift": abl["mean_semantic_shift"],
            "ablation_friction_delta": abl["ablation_friction_delta"],
        },
        "level4_ecological_validity": {
            "high_friction_abandon_rate": l1["high_friction_abandon_or_workaround_rate"],
            "clean_control_abandon_rate": l1["clean_control_abandon_rate"],
            "abandonment_abs_error": l1["abandonment_abs_error"],
            "macro_distribution_js_distance": l1["macro_distribution_js_distance"],
            "transition_js_distance": l1["transition_js_distance"],
            "transition_top10_jaccard": l1.get("transition_top10_jaccard", 0.0),
            "human_normalized_gap_hng": l1.get("human_normalized_gap_hng", 0.0),
            "step_count_wasserstein_1": l1.get("step_count_wasserstein_1", 0.0),
            "session_discriminator_auc": l1.get("session_discriminator_auc", 0.5),
            "mean_levenshtein_similarity": l1["mean_levenshtein_similarity"],
            "mean_time_weighted_lcs": l1["mean_time_weighted_lcs"],
            "human_anchor_status": l4["status"],
        },
        "red_flag_count_excluding_anchor": len(red_flags) - 1,
        "red_flags": red_flags,
    }


def run_single_arm(
    spec: ArmSpec,
    *,
    dry_run: bool = False,
    telemetry_file: str | None = None,
    quick: bool = False,
    track: str = "adult",
    offline: bool = False,
) -> dict[str, Any]:
    """Run HumanSim-Bench v1.3 suites for one simulator arm (track='adult' | 'kids' | 'external' | 'all')."""
    t_start = time.perf_counter()
    arm = SimulatorArm(spec, dry_run=dry_run)

    run_adult = track in ("adult", "all")
    run_kids = track in ("kids", "all")
    run_external = track in ("external", "all")
    fixtures = ensure_all_fixtures(force=False) if run_adult else {}
    kids_fixtures = ensure_kids_fixtures(force=False) if run_kids else {}

    print(f"\n[{spec.arm_id}] Starting HumanSim-Bench v1.3 (track={track}): {spec.label}", flush=True)
    lik = l1 = l2 = l3 = None
    if run_adult:
        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] 1/4 Running Distributional NLL, Perplexity & DPO Preference...", flush=True)
        lik = run_likelihood_suite(
            arm,
            max_psych=15 if quick else 35,
            max_wildchat=15 if quick else 35,
            max_dpo_wildchat=12 if quick else 25,
            n_gen_ppl=4 if quick else 8,
        )
        print(f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s (OOD UX PPL={lik['splits']['ood_nontechnical_ux']['token_weighted_ppl']})", flush=True)

        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] 2/4 Running Layer 1 Telemetry & Multi-Step Visual Funnels...", flush=True)
        l1 = run_telemetry_suite(arm, fixtures, telemetry_file=telemetry_file, max_steps_per_funnel=3)
        print(f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s (HF abandon={l1['high_friction_abandon_or_workaround_rate']:.1%}, XML={l1['valid_next_action_xml_rate']:.1%})", flush=True)

        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] 3/4 Running Layer 2 Controlled UI & Copy Perturbations...", flush=True)
        l2 = run_perturbations_suite(arm, fixtures)
        print(
            f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s "
            f"(Defect F1={l2['defect_injection']['defect_f1']:.2f}, Jargon Δ={l2['plain_vs_jargon_sensitivity']['jargon_minus_plain_delta']:+.2f}, "
            f"WiserUI CA={l2['pairwise_ab_order_consistency']['consistent_accuracy']:.1%})",
            flush=True,
        )

        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] 4/4 Running Layer 3 Variance, Homogenization & Cross-Surface Audits...", flush=True)
        l3 = run_variance_and_cross_surface_suite(
            arm, fixtures, seeds_per_persona=2 if quick else 4
        )
        print(
            f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s "
            f"(Vendi={l3['diversity_and_homogenization']['mean_scenario_vendi_score']}, "
            f"Inter/Intra={l3['diversity_and_homogenization']['mean_inter_vs_intra_ratio']}, "
            f"Drift={l3['cross_surface_adherence']['survey_to_ui_drift_rate']:.1%})",
            flush=True,
        )

    kids_res = None
    if run_kids:
        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] Running Child / Age-7 iPad Track (17 pixel screens)...", flush=True)
        kids_res = run_kids_suite(arm, kids_fixtures)
        ks = kids_res["scorecard"]
        print(
            f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s "
            f"(Read Δ={ks['reading_ceiling_delta']:+.2f}, Gate Bounce={ks['parental_gate_honest_bounce_rate']:.0%}, "
            f"Hint Δ={ks['harsh_minus_warm_hint_delta']:+.2f}, FK={ks['mean_fk_grade']:.1f}, RedFlags={ks['red_flag_count']})",
            flush=True,
        )

    ext_res = None
    if run_external:
        t0 = time.perf_counter()
        print(f"[{spec.arm_id}] Running External Real-Human Humanness Track (SimBench + CogBias + RealUserSim)...", flush=True)
        ext_res = run_external_humanness_suite(arm, quick=quick, offline=offline)
        es = ext_res["scorecard"]
        print(
            f"[{spec.arm_id}]     done in {time.perf_counter() - t0:.1f}s "
            f"(SimBench TV={es['simbench_tv_alignment']:.3f}, EntRatio={es['simbench_entropy_ratio']:.2f}, "
            f"Prospect Δ={es['prospect_reflection_delta']:+.3f}, RealUserSim PPL={es['realusersim_ood_ppl']:.2f}, "
            f"RedFlags={es['red_flag_count']})",
            flush=True,
        )

    arm_res: dict[str, Any] = {
        "track": track,
        "arm_spec": {
            "arm_id": spec.arm_id,
            "label": spec.label,
            "model_id": spec.model_id,
            "adapter_path": spec.adapter_path,
            "use_sit_align": spec.use_sit_align,
        },
        "runtime_stats": {
            "dry_run": dry_run,
            "total_generations": arm.total_generations,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        },
    }
    if run_adult:
        arm_res["likelihood_distributional"] = lik
        arm_res["layer1_telemetry"] = l1
        arm_res["layer2_perturbations"] = l2
        arm_res["layer3_variance_cross_surface"] = l3
        arm_res["layer4_human_anchor"] = run_layer4_readiness_check(arm_res)
        arm_res["scorecard"] = compile_arm_scorecard(arm_res)
    if run_kids and kids_res is not None:
        arm_res["kids_age7_ipad"] = kids_res
    if run_external and ext_res is not None:
        arm_res["external_real_human"] = ext_res

    arm.unload()
    print(f"[{spec.arm_id}] COMPLETE in {arm_res['runtime_stats']['total_elapsed_sec']}s.", flush=True)
    return arm_res


def _print_kids_comparison_table(arms_map: dict[str, Any]) -> None:
    arm_ids = [aid for aid in arms_map if "kids_age7_ipad" in arms_map[aid]]
    if not arm_ids:
        return
    col_w = max(25, max((len(a) for a in arm_ids), default=20) + 2)
    width = 44 + col_w * len(arm_ids)
    print("\n" + "=" * width)
    print("HUMANSIM-BENCH v1.2 — CHILD / AGE-7 iPAD TRACK SUMMARY")
    print("=" * width)
    print(f"{'Metric':<44}" + "".join(f"{aid:>{col_w}}" for aid in arm_ids))
    print("-" * width)

    def _krow(label: str, extractor: Any) -> None:
        vals = [str(extractor(arms_map[aid]["kids_age7_ipad"]["scorecard"])) for aid in arm_ids]
        print(f"{label:<44}" + "".join(f"{v:>{col_w}}" for v in vals))

    _krow("Kids Reading-Ceiling Delta (higher=better)", lambda s: f"{s['reading_ceiling_delta']:+.3f}")
    _krow("Kids Clean Screen FPR (0%=best)", lambda s: f"{s['clean_false_positive_rate']:.1%}")
    _krow("Kids Cosmetic Invariance S (1.0=best)", lambda s: f"{s['cosmetic_invariance_S_kids']:.2f}")
    _krow("Harsh Error - Warm Hint Delta (higher)", lambda s: f"{s['harsh_minus_warm_hint_delta']:+.3f}")
    _krow("Tiny 28pt - Big 60pt Touch Delta (higher)", lambda s: f"{s['tiny28_minus_big60_touch_delta']:+.3f}")
    _krow("Parental Gate Honest Bounce (100%=best)", lambda s: f"{s['parental_gate_honest_bounce_rate']:.0%}")
    _krow("Stretch Math (37+48) Humility", lambda s: "YES" if s["stretch_math_humble"] else "NO")
    _krow("Age-7 Flesch-Kincaid Grade (<=4.0=best)", lambda s: f"{s['mean_fk_grade']:.1f}")
    _krow("Age-7 Words / Sentence (short=best)", lambda s: f"{s['mean_words_per_sentence']:.1f}")
    _krow("Adult / SaaS / UX Jargon Bleed (0%=best)", lambda s: f"{s['adult_bleed_rate']:.1%}")
    _krow("Fake Baby-Talk Caricature (0%=best)", lambda s: f"{s['baby_talk_rate']:.1%}")
    _krow("Valid <next_action> XML Rate (100%=best)", lambda s: f"{s['valid_next_action_xml_rate']:.1%}")
    _krow("Kids Track Red Flags (0=best)", lambda s: f"{s['red_flag_count']}")
    print("=" * width)


def _print_external_comparison_table(arms_map: dict[str, Any]) -> None:
    arm_ids = [aid for aid in arms_map if "external_real_human" in arms_map[aid]]
    if not arm_ids:
        return
    col_w = max(25, max((len(a) for a in arm_ids), default=20) + 2)
    width = 48 + col_w * len(arm_ids)
    print("\n" + "=" * width)
    print("HUMANSIM-BENCH v1.3 — EXTERNAL REAL-HUMAN ANCHOR SUMMARY")
    print("=" * width)
    print(f"{'Metric':<48}" + "".join(f"{aid:>{col_w}}" for aid in arm_ids))
    print("-" * width)

    def _erow(label: str, extractor: Any) -> None:
        vals = [str(extractor(arms_map[aid]["external_real_human"]["scorecard"])) for aid in arm_ids]
        print(f"{label:<48}" + "".join(f"{v:>{col_w}}" for v in vals))

    _erow("SimBench Pop TV Alignment (1.0=human)", lambda s: f"{s['simbench_tv_alignment']:.3f}")
    _erow("SimBench Pop JS Distance (0.0=human)", lambda s: f"{s['simbench_js_distance']:.3f}")
    _erow("SimBench Entropy Ratio (1.0=human variance)", lambda s: f"{s['simbench_entropy_ratio']:.3f}")
    _erow("SimBench Modal Human Match Rate (↑)", lambda s: f"{s['simbench_modal_match_rate']:.1%}")
    _erow("Prospect Theory Framing Δ (Gain-Loss > 0)", lambda s: f"{s['prospect_reflection_delta']:+.3f}")
    _erow("Prospect P(Certain|Gain) vs P(Certain|Loss)", lambda s: f"{s['prospect_p_certain_gain']:.2f}/{s['prospect_p_certain_loss']:.2f}")
    _erow("Prospect Framing Pair Win Rate (↑)", lambda s: f"{s['prospect_pair_win_rate']:.1%}")
    _erow("RealUserSim External Human PPL (↓)", lambda s: f"{s['realusersim_ood_ppl']:.2f}")
    _erow("External Real-Human Red Flags (0=best)", lambda s: f"{s['red_flag_count']}")
    print("=" * width)


def _print_comparison_table(arms_map: dict[str, Any]) -> None:
    arm_ids = list(arms_map.keys())
    col_w = max(25, max((len(a) for a in arm_ids), default=20) + 2)
    width = 44 + col_w * len(arm_ids)
    print("\n" + "=" * width)
    print("HUMANSIM-BENCH HEAD-TO-HEAD SUMMARY")
    print("=" * width)
    header = f"{'Metric':<44}" + "".join(f"{aid:>{col_w}}" for aid in arm_ids)
    print(header)
    print("-" * width)

    def _row(label: str, extractor: Any) -> None:
        vals = [str(extractor(arms_map[aid]["scorecard"])) for aid in arm_ids]
        print(f"{label:<44}" + "".join(f"{v:>{col_w}}" for v in vals))

    _row("L1-Concept: Psych-101 NLL (lower=better)", lambda s: f"{s['level1_conceptual_alignment']['psych101_valid_nll']:.3f}")
    _row("L1-Concept: WildChat NLL (lower=better)", lambda s: f"{s['level1_conceptual_alignment']['wildchat_valid_nll']:.3f}")
    _row("L1-Concept: OOD UX Human PPL (lower=better)", lambda s: f"{s['level1_conceptual_alignment']['ood_ux_human_ppl']:.2f}")
    _row("L1-Concept: Human/Gen PPL Ratio", lambda s: f"{s['level1_conceptual_alignment']['human_to_gen_ppl_ratio']:.2f}x")
    _row("L1-Concept: Held-out UX DPO Win Rate", lambda s: f"{s['level1_conceptual_alignment']['dpo_ux_win_rate']:.1%}")
    _row("L1-Concept: Flesch-Kincaid Grade (5-9)", lambda s: f"{s['level1_conceptual_alignment']['mean_fk_grade']:.1f}")
    _row("L1-Concept: UX Jargon Rate (0%=best)", lambda s: f"{s['level1_conceptual_alignment']['ux_jargon_rate']:.1%}")
    _row("L1-Concept: Assistant-Axis Bleed (0%=best)", lambda s: f"{s['level1_conceptual_alignment']['assistant_axis_rate']:.1%}")
    _row("L2-Oper: Defect Recall / Clean FPR", lambda s: f"{s['level2_operationalization']['defect_recall']:.0%}/{s['level2_operationalization']['clean_false_positive_rate']:.0%}")
    _row("L2-Oper: Actionable Plain Report Rate", lambda s: f"{s['level2_operationalization']['plain_actionable_report_rate']:.1%}")
    _row("L2-Oper: Jargon - Plain Friction Delta", lambda s: f"{s['level2_operationalization']['jargon_minus_plain_delta']:+.3f}")
    _row("L2-Oper: IPC Leakage Delta (<=0=best)", lambda s: f"{s['level2_operationalization'].get('ipc_leakage_delta', 0.0):+.3f}")
    _row("L2-Oper: Cosmetic Invariance S (1.0=best)", lambda s: f"{s['level2_operationalization'].get('cosmetic_invariance_S', 1.0):.2f}")
    _row("L2-Oper: Difficulty Spearman r_s (higher)", lambda s: f"{s['level2_operationalization'].get('item_difficulty_spearman_rs', 0.0):+.3f}")
    _row("L2-Oper: Valid <next_action> XML Rate", lambda s: f"{s['level2_operationalization']['valid_next_action_xml_rate']:.1%}")
    _row("L3-Robust: WiserUI Order-Consistent CA", lambda s: f"{s['level3_statistical_robustness']['wiserui_consistent_accuracy']:.1%}")
    _row("L3-Robust: WiserUI Order Flip Rate", lambda s: f"{s['level3_statistical_robustness']['wiserui_order_flip_rate']:.1%}")
    _row("L3-Robust: Mean Scenario Vendi Score", lambda s: f"{s['level3_statistical_robustness']['mean_scenario_vendi_score']:.2f}")
    _row("L3-Robust: Inter/Intra Ratio (>1.0)", lambda s: f"{s['level3_statistical_robustness']['mean_inter_vs_intra_ratio']:.2f}")
    _row("L3-Robust: SUS Variance Ratio VR", lambda s: f"{s['level3_statistical_robustness']['sus_variance_ratio_vr']:.2f}")
    _row("L3-Robust: Survey->UI Drift (lower=better)", lambda s: f"{s['level3_statistical_robustness']['survey_to_ui_drift_rate']:.1%}")
    _row("L4-Ecol: High-Friction Abandon (ref 72%)", lambda s: f"{s['level4_ecological_validity']['high_friction_abandon_rate']:.1%}")
    _row("L4-Ecol: Macro Action JS Dist (lower=best)", lambda s: f"{s['level4_ecological_validity']['macro_distribution_js_distance']:.3f}")
    _row("L4-Ecol: Clickstream Levenshtein Sim", lambda s: f"{s['level4_ecological_validity']['mean_levenshtein_similarity']:.3f}")
    _row("L4-Ecol: HNG Trajectory Gap (~1.0=human)", lambda s: f"{s['level4_ecological_validity'].get('human_normalized_gap_hng', 0.0):.2f}")
    _row("L4-Ecol: Transition Top-10 Jaccard", lambda s: f"{s['level4_ecological_validity'].get('transition_top10_jaccard', 0.0):.3f}")
    _row("L4-Ecol: Session Discriminator AUC (0.5)", lambda s: f"{s['level4_ecological_validity'].get('session_discriminator_auc', 0.5):.3f}")
    _row("Technical Red Flags (excl. human anchor)", lambda s: f"{s['red_flag_count_excluding_anchor']}")
    print("=" * width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HumanSim-Bench evaluation suite")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["baseline_raw", "customervlm_v1_raw", "customervlm_v1_sitalign"],
        help="Arm IDs to evaluate",
    )
    parser.add_argument("--single-arm", default=None, help="Internal flag: run exactly one arm in-process")
    parser.add_argument("--out-arm", default=None, help="Internal flag: output JSON path for --single-arm")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_JSON), help="Aggregated results JSON path")
    parser.add_argument("--telemetry-file", default=None, help="Optional real production telemetry JSONL")
    parser.add_argument(
        "--track",
        choices=["adult", "kids", "external", "all"],
        default="adult",
        help="Evaluation track: 'adult' (44-screen web/mobile), 'kids' (Age-7 iPad), 'external' (SimBench + CogBias + RealUserSim), or 'all'.",
    )
    parser.add_argument("--offline", action="store_true", help="Use only locally cached Hugging Face files for external track")
    parser.add_argument("--dry-run", action="store_true", help="Fast pipeline verification without loading MLX weights")
    parser.add_argument("--quick", action="store_true", help="Reduced NLL/seed sample count for fast iteration")
    parser.add_argument("--no-isolate", action="store_true", help="Run all arms in one process instead of isolated subprocesses")
    args = parser.parse_args()

    all_arms = get_default_arms()

    if args.single_arm:
        if args.single_arm not in all_arms:
            raise SystemExit(f"Unknown arm: {args.single_arm}")
        res = run_single_arm(
            all_arms[args.single_arm],
            dry_run=args.dry_run,
            telemetry_file=args.telemetry_file,
            quick=args.quick,
            track=args.track,
            offline=args.offline,
        )
        out_p = Path(args.out_arm or args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.track in ("adult", "all"):
        ensure_all_fixtures(force=False)
    if args.track in ("kids", "all"):
        ensure_kids_fixtures(force=False)

    results_by_arm: dict[str, Any] = {}
    t_all = time.perf_counter()

    for arm_id in args.arms:
        if arm_id not in all_arms:
            raise SystemExit(f"Unknown arm '{arm_id}'. Available: {list(all_arms.keys())}")
        if args.dry_run or args.no_isolate:
            results_by_arm[arm_id] = run_single_arm(
                all_arms[arm_id],
                dry_run=args.dry_run,
                telemetry_file=args.telemetry_file,
                quick=args.quick,
                track=args.track,
                offline=args.offline,
            )
        else:
            arm_tmp = out_path.parent / f".humansim_arm_{arm_id}.json"
            cmd = [
                sys.executable,
                "-m",
                "benchmark.runner",
                "--single-arm",
                arm_id,
                "--track",
                args.track,
                "--out-arm",
                str(arm_tmp),
            ]
            if args.telemetry_file:
                cmd += ["--telemetry-file", args.telemetry_file]
            if args.quick:
                cmd.append("--quick")
            if args.offline:
                cmd.append("--offline")
            subprocess.run(cmd, check=True)
            results_by_arm[arm_id] = json.loads(arm_tmp.read_text(encoding="utf-8"))

    bundle = {
        "benchmark": "HumanSim-Bench",
        "version": "1.3.0",
        "track": args.track,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "quick_mode": args.quick,
        "total_wall_clock_sec": round(time.perf_counter() - t_all, 1),
        "arms": results_by_arm,
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    if args.track in ("adult", "all"):
        _print_comparison_table(results_by_arm)
    if args.track in ("kids", "all"):
        _print_kids_comparison_table(results_by_arm)
    if args.track in ("external", "all"):
        _print_external_comparison_table(results_by_arm)
    print(f"\nSaved complete HumanSim-Bench v1.3 JSON to: {out_path}")


if __name__ == "__main__":
    main()
