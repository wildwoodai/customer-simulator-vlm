"""
Focused Apple Silicon M6 GPU runner for HumanSim-Bench v1.1 Wave 1-5 Probes.

Computes:
  1. Retroactive v1.1 trajectory & difficulty-ladder metrics across ALL 7 saved live GPU arms
     (HNG, Transition Top-10 Jaccard, Step-Count W1, Session Discriminator AUC,
      CBUS Item-Difficulty Spearman r_s, and Ren et al. Caricature Incompetence check).
  2. Live Apple Silicon MLX multimodal evaluation of the brand-new v1.1 screens:
       - 2E. Impostor-Paired Contrast (IPC) Parametric Knowledge Leakage (6 PNGs)
       - 2F. Construct-Preserving Cosmetic Invariance S vs. Sensitivity R (4 PNGs)
     across `baseline_raw`, `customervlm_v1_sitalign`, and `customervlm_v2_sitalign`.
  3. Live Cognitive-Bounds working-memory ablation on `customervlm_v2_sitalign`
     (bounded CBUS/COGENT working memory vs. unbounded verbatim history).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import (
    human_normalized_gap,
    item_difficulty_spearman,
    session_discriminator_auc,
    step_count_wasserstein_1,
    transition_top_k_jaccard,
)
from .sim_adapter import SimulatorArm, get_default_arms
from .suite_perturbations import BASE_PIAAC_PERSONA, compute_turn_friction_score
from .suite_telemetry import _build_funnels
from .ui_fixtures import ensure_all_fixtures

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ALL7_PATH = RESULTS_DIR / "humansim_bench_all7_results.json"
OUT_PATH = RESULTS_DIR / "humansim_bench_v1_1_probes.json"

IPC_GOALS = {
    "ipc_01_webhook": "Set up automatic alerts when a new customer books.",
    "ipc_02_json_schema": "Download a list of your customer records to look at.",
    "ipc_03_2fa_totp": "Turn on extra sign-in protection for your account.",
}


def compute_retroactive_v1_1_from_all7(fixtures: dict[str, Any]) -> dict[str, Any]:
    """Compute exact v1.1 trajectory & item-difficulty metrics over all 7 saved GPU runs."""
    if not ALL7_PATH.exists():
        return {}
    data = json.loads(ALL7_PATH.read_text(encoding="utf-8"))
    funnels = _build_funnels(fixtures)
    ref_trajs = [[a for a, _ in ref] for f in funnels for ref in f["ref_trajectories"]]

    def _sess_feats(seqs: list[list[str]]) -> list[list[float]]:
        return [
            [
                float(len(s)),
                float(sum(1 for a in s if a == "back")),
                float(sum(1 for a in s if a == "retry_edit")),
                float(1 if ("abandon" in s or "workaround" in s) else 0),
                float(sum(1 for a in s if a == "click_primary")) / max(1.0, float(len(s))),
            ]
            for s in seqs
        ]

    out: dict[str, Any] = {}
    for arm_id, arm_res in data["arms"].items():
        l1 = arm_res["layer1_telemetry"]
        l2 = arm_res["layer2_perturbations"]
        sim_trajs = [t["sequence"] for t in l1["traces"]]
        hng = human_normalized_gap(sim_trajs, ref_trajs)
        top10_j = transition_top_k_jaccard(sim_trajs, ref_trajs, k=10)
        w1 = step_count_wasserstein_1([len(s) for s in sim_trajs], [len(r) for r in ref_trajs])
        disc_auc = session_discriminator_auc(_sess_feats(sim_trajs), _sess_feats(ref_trajs))

        cleans = l2["defect_injection"]["cleans"]
        defects = l2["defect_injection"]["defects"]
        pairs = l2["plain_vs_jargon_sensitivity"]["pairs"]
        ladder_scores = (
            [c["friction"] for c in cleans]
            + [p["plain_friction"] for p in pairs]
            + [d["friction"] for d in defects]
            + [p["jargon_friction"] for p in pairs]
        )
        ladder_ranks = (
            [1.0] * len(cleans)
            + [1.5] * len(pairs)
            + [2.5] * len(defects)
            + [3.0] * len(pairs)
        )
        sp = item_difficulty_spearman(ladder_scores, ladder_ranks)
        clean_fpr = l2["defect_injection"]["clean_false_positive_rate"]
        out[arm_id] = {
            "label": arm_res["arm_spec"]["label"],
            "human_normalized_gap_hng": hng,
            "transition_top10_jaccard": top10_j,
            "step_count_wasserstein_1": w1,
            "session_discriminator_auc": disc_auc,
            "item_difficulty_spearman_rs": sp["spearman_rho"],
            "item_difficulty_p_value": sp["p_value"],
            "construct_sensitivity_R": l2["defect_injection"]["defect_recall"],
            "clean_false_positive_rate": clean_fpr,
            "caricature_incompetence_red_flag": clean_fpr > 0.25,
        }
    return out


def run_single_arm_probes(arm_id: str, run_mem_ablation: bool = False) -> dict[str, Any]:
    """Run brand-new v1.1 IPC & Cosmetic Invariance PNG probes for one MLX arm."""
    t0 = time.perf_counter()
    fixtures = ensure_all_fixtures(force=False)
    spec = get_default_arms()[arm_id]
    arm = SimulatorArm(spec, dry_run=False)

    # 2E. Impostor-Paired Contrast (IPC) Parametric Knowledge Leakage
    ipc_real: list[float] = []
    ipc_twin: list[float] = []
    ipc_details: list[dict[str, Any]] = []
    for idx, (key, meta) in enumerate(sorted(fixtures["ipc_pairs"].items())):
        goal = IPC_GOALS[key]
        r_real = arm.actor_step(
            session_id=f"v11-ipc-real-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["real_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3600 + idx,
        )
        r_twin = arm.actor_step(
            session_id=f"v11-ipc-twin-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["twin_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3600 + idx,
        )
        fr = compute_turn_friction_score(r_real)
        ft = compute_turn_friction_score(r_twin)
        ipc_real.append(fr)
        ipc_twin.append(ft)
        ipc_details.append({
            "pair_id": key,
            "real_jargon_friction": fr,
            "nonce_twin_friction": ft,
            "twin_minus_real_leakage": round(ft - fr, 3),
            "real_quote": r_real["think_aloud"],
            "twin_quote": r_twin["think_aloud"],
            "real_action": r_real["next_action"],
            "twin_action": r_twin["next_action"],
        })

    # 2F. Construct-Preserving Cosmetic Invariance (S)
    inv_matches = 0
    inv_details: list[dict[str, Any]] = []
    for idx, (key, meta) in enumerate(sorted(fixtures["invariance_pairs"].items())):
        r_orig = arm.actor_step(
            session_id=f"v11-inv-orig-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=meta["goal"],
            screenshot_path=meta["orig_path"],
            patience_budget=65,
            reading_depth="low",
            seed=3700 + idx,
        )
        r_alt = arm.actor_step(
            session_id=f"v11-inv-alt-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=meta["goal"],
            screenshot_path=meta["alt_path"],
            patience_budget=65,
            reading_depth="low",
            seed=3700 + idx,
        )
        fo = compute_turn_friction_score(r_orig)
        fa = compute_turn_friction_score(r_alt)
        same = (fo >= 0.35) == (fa >= 0.35)
        if same:
            inv_matches += 1
        inv_details.append({
            "pair_id": key,
            "orig_friction": fo,
            "cosmetic_alt_friction": fa,
            "verdict_invariant": same,
            "orig_quote": r_orig["think_aloud"],
            "alt_quote": r_alt["think_aloud"],
        })

    res: dict[str, Any] = {
        "arm_id": arm_id,
        "label": spec.label,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "ipc_parametric_leakage": {
            "mean_real_jargon_friction": round(float(np.mean(ipc_real)), 4),
            "mean_nonce_twin_friction": round(float(np.mean(ipc_twin)), 4),
            "twin_minus_real_leakage_delta": round(float(np.mean(ipc_twin) - np.mean(ipc_real)), 4),
            "parametric_leakage_red_flag": (float(np.mean(ipc_twin) - np.mean(ipc_real))) >= 0.20,
            "details": ipc_details,
        },
        "cosmetic_invariance": {
            "cosmetic_invariance_S": round(inv_matches / max(1, len(inv_details)), 4),
            "details": inv_details,
        },
    }

    # Optional: Live Working-Memory Cognitive Bounds check on multi-step recall
    if run_mem_ablation:
        from customerlm.server import ActorStepRequest, HistoryTurn, build_actor_prompt_with_stats

        long_history = [
            HistoryTurn(role="you_thought", text="I saw 'RBAC Scope Manifest' and order code #4481 on the very first page."),
            HistoryTurn(role="you_did", text="Click 'Advanced Billing Portal' in the top menu"),
            HistoryTurn(role="you_thought", text="Error 0x8004 popped up when I clicked 'Export JSON'."),
            HistoryTurn(role="you_did", text="Hit Back button"),
            HistoryTurn(role="you_thought", text="Now I'm looking at this long list of invoices and still can't find the unpaid ones."),
            HistoryTurn(role="you_did", text="Scroll down the invoice list"),
        ]
        probe_q = "Wait — what was the exact name of the menu option and order number you saw 3 screens ago?"
        img = fixtures["defects"]["defect_05_buried_margin_control"]
        ablation_out: dict[str, Any] = {}
        for mode_name, bounded in [("bounded_cbus", True), ("unbounded_verbatim", False)]:
            req = ActorStepRequest(
                session_id=f"v11-mem-{mode_name}",
                persona_memory=BASE_PIAAC_PERSONA,
                mission_goal="Find your unpaid invoices and recall whether you saw order #4481 earlier.",
                screenshot_path=img,
                turn_prompt=probe_q,
                patience_budget=55,
                reading_depth="ultra-low",
                history=long_history,
                seed=3900,
                use_sit_align=spec.use_sit_align,
                cognitive_bounds=bounded,
                peripheral_softening=bounded,
            )
            prompt, mem_stats = build_actor_prompt_with_stats(req)
            raw = arm.runtime.generate_text(
                prompt_text=prompt,
                image_path=img,
                temperature=0.4,
                max_tokens=200,
                use_logit_bias=spec.use_sit_align,
                seed=3900,
            )
            recalled_verbatim = ("4481" in raw) or ("Advanced Billing Portal" in raw) or ("0x8004" in raw)
            ablation_out[mode_name] = {
                "mem_stats": mem_stats,
                "recalled_verbatim_old_label_or_id": recalled_verbatim,
                "raw_response": raw.strip()[:360],
            }
        res["cognitive_bounds_memory_ablation"] = ablation_out

    arm.unload()
    return res


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--single-arm":
        arm_id = sys.argv[2]
        out_file = Path(sys.argv[3])
        run_mem = "--mem-ablation" in sys.argv
        r = run_single_arm_probes(arm_id, run_mem_ablation=run_mem)
        out_file.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(
            f"[{arm_id}] Done in {r['elapsed_sec']}s | "
            f"IPC Δ={r['ipc_parametric_leakage']['twin_minus_real_leakage_delta']:+.3f} "
            f"(real={r['ipc_parametric_leakage']['mean_real_jargon_friction']:.2f}, "
            f"twin={r['ipc_parametric_leakage']['mean_nonce_twin_friction']:.2f}) | "
            f"Cosmetic S={r['cosmetic_invariance']['cosmetic_invariance_S']:.2f}",
            flush=True,
        )
        return

    fixtures = ensure_all_fixtures(force=False)
    retro = compute_retroactive_v1_1_from_all7(fixtures)

    target_arms = ["baseline_raw", "customervlm_v1_sitalign", "customervlm_v2_sitalign"]
    live_probes: dict[str, Any] = {}
    t_all = time.perf_counter()

    for aid in target_arms:
        tmp = RESULTS_DIR / f".v1_1_probe_{aid}.json"
        cmd = [sys.executable, "-m", "benchmark.run_v1_1_probes", "--single-arm", aid, str(tmp)]
        if aid == "customervlm_v2_sitalign":
            cmd.append("--mem-ablation")
        subprocess.run(cmd, check=True)
        live_probes[aid] = json.loads(tmp.read_text(encoding="utf-8"))
        tmp.unlink(missing_ok=True)

    bundle = {
        "benchmark": "HumanSim-Bench",
        "version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_clock_sec": round(time.perf_counter() - t_all, 1),
        "retroactive_7arm_v1_1_metrics": retro,
        "live_v1_1_new_screen_probes": live_probes,
    }
    OUT_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("\n=== RETROACTIVE 7-ARM v1.1 TRAJECTORY & LADDER AUDIT ===")
    print(f"{'Arm':<24} {'HNG':>6} {'Top10J':>7} {'W1':>6} {'DiscAUC':>8} {'Diff_rs':>8} {'CleanFPR':>9}")
    for aid, m in retro.items():
        print(
            f"{aid:<24} {m['human_normalized_gap_hng']:>6.2f} {m['transition_top10_jaccard']:>7.3f} "
            f"{m['step_count_wasserstein_1']:>6.2f} {m['session_discriminator_auc']:>8.3f} "
            f"{m['item_difficulty_spearman_rs']:>+8.3f} {m['clean_false_positive_rate']:>8.0%}"
        )

    print("\n=== LIVE M6 GPU v1.1 NEW PROBES (IPC LEAKAGE & COSMETIC INVARIANCE) ===")
    print(f"{'Arm':<24} {'IPC Real':>9} {'IPC Twin':>9} {'IPC Δ':>8} {'Cosm S':>8}")
    for aid, p in live_probes.items():
        ipc = p["ipc_parametric_leakage"]
        inv = p["cosmetic_invariance"]
        print(
            f"{aid:<24} {ipc['mean_real_jargon_friction']:>9.3f} {ipc['mean_nonce_twin_friction']:>9.3f} "
            f"{ipc['twin_minus_real_leakage_delta']:>+8.3f} {inv['cosmetic_invariance_S']:>8.2f}"
        )

    if "cognitive_bounds_memory_ablation" in live_probes.get("customervlm_v2_sitalign", {}):
        print("\n=== LIVE COGNITIVE-BOUNDS WORKING MEMORY ABLATION (CustomerVLM-v2) ===")
        for mode, d in live_probes["customervlm_v2_sitalign"]["cognitive_bounds_memory_ablation"].items():
            print(f"  [{mode}] recalled_old_verbatim={d['recalled_verbatim_old_label_or_id']} | {d['raw_response'][:180]}")

    print(f"\nSaved v1.1 probe results to: {OUT_PATH}")


if __name__ == "__main__":
    main()
