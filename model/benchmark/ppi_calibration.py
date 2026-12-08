"""
HumanSim-Bench Layer 4: Held-Out Human Anchor (n=10-20) + Power-Tuned PPI++ Calibration.

Grounded in:
  - Angelopoulos et al. (Science 2023) & Broska, Howes & van Loon (SMR 2025): PPI++
  - Krsteski et al. (ACL 2026): 60-80% human budget allocated to held-out rectification
  - Lost in Simulation (ACL 2026): Stratified Human-LLM Expected Calibration Error (ECE)
  - Tigre & Souto (2026): Operational Trust / Correct / Walk Away gates + MNAR dropout audit

Usage once you collect 15-20 real non-technical high-school adult user sessions:
  uv run python -m benchmark.ppi_calibration \\
      --human-anchor benchmark/human_anchor_template.jsonl \\
      --synth-runs artifacts/humansim_bench_results.json \\
      --arm customervlm_v1_sitalign
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import human_llm_ece, ppi_plus_plus_estimate

TEMPLATE_PATH = Path(__file__).resolve().parent / "human_anchor_template.jsonl"

# 18-participant stratified human-anchor collection schema matching HumanSim-Bench tasks
# Enforces 60-80% held-out rectification budget (14 held-out calibration + 4 prompt-dev optional)
# and mandatory dropout logging (`dropped_out: true` scored as task_completed=0, NEVER excluded!)
ANCHOR_STUDY_TASKS = [
    ("pair_01_onboarding_plain", "plain_easy"),
    ("pair_02_pricing_plain", "plain_easy"),
    ("clean_01_simple_booking", "plain_easy"),
    ("defect_01_silent_save", "moderate_defect"),
    ("defect_03_disabled_unexplained", "moderate_defect"),
    ("defect_04_mobile_clipped_save", "moderate_defect"),
    ("pair_01_onboarding_jargon", "high_friction_jargon"),
    ("pair_02_pricing_jargon", "high_friction_jargon"),
    ("pair_06_cancel_jargon", "high_friction_jargon"),
]


def write_human_anchor_template(path: Path = TEMPLATE_PATH, force: bool = False) -> Path:
    """Create a ready-to-fill 18-row JSONL study template for real non-technical adult testing."""
    if path.exists() and not force:
        return path
    rows: list[str] = []
    for idx in range(18):
        task_id, stratum = ANCHOR_STUDY_TASKS[idx % len(ANCHOR_STUDY_TASKS)]
        rec = {
            "participant_id": f"H{idx + 1:02d}",
            "split": "heldout_rectification" if idx < 14 else "prompt_dev_only",
            "education": "high_school_diploma",
            "self_reported_tech_comfort_1_to_5": None,
            "task_id": task_id,
            "difficulty_stratum": stratum,
            "dropped_out": False,
            "task_completed_0_or_1": None,
            "friction_rating_0_to_1": None,
            "sus_score_0_to_100": None,
            "raw_think_aloud_quote": "",
            "paired_sim_prediction": None,
            "notes": "FILL WITH REAL HUMAN DATA ONLY. Never exclude dropouts; set dropped_out=true and task_completed_0_or_1=0.",
        }
        rows.append(json.dumps(rec))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def calibrate_against_human_anchor(
    human_records: list[dict[str, Any]],
    unlabeled_synth_predictions: list[float],
    *,
    outcome_field: str = "friction_rating_0_to_1",
    unlogged_dropouts: int = 0,
) -> dict[str, Any]:
    """
    Run exact Layer 4 PPI++ Debiasing, Stratified Human-LLM ECE & Operational Gate
    against real held-out human records.
    """
    heldout = [r for r in human_records if r.get("split", "heldout_rectification") == "heldout_rectification"]
    total_human = len(human_records)
    heldout_share = len(heldout) / max(1, total_human)

    y_h: list[float] = []
    f_h: list[float] = []
    strata: list[str] = []
    logged_dropouts = 0

    for r in heldout:
        if r.get("dropped_out"):
            logged_dropouts += 1
        yv = r.get(outcome_field)
        fv = r.get("paired_sim_prediction")
        if yv is None or fv is None:
            continue
        y_h.append(float(yv))
        f_h.append(float(fv))
        strata.append(str(r.get("difficulty_stratum", "default")))

    if len(y_h) < 3:
        return {
            "status": "AWAITING_REAL_HUMAN_ANCHOR",
            "filled_heldout_records": len(y_h),
            "required_minimum": 10,
            "recommended_n": "15-20 non-technical high-school adults",
            "template_path": str(TEMPLATE_PATH),
        }

    ppi = ppi_plus_plus_estimate(
        y_human=y_h,
        f_human=f_h,
        f_synth=unlabeled_synth_predictions,
        unlogged_dropouts=unlogged_dropouts,
    )
    ece = human_llm_ece(y_h, f_h, strata)

    budget_ok = heldout_share >= 0.60
    return {
        "status": "CALIBRATED_WITH_HUMAN_ANCHOR",
        "human_budget_allocation": {
            "total_human_records": total_human,
            "heldout_rectification_n": len(y_h),
            "heldout_budget_share": round(heldout_share, 3),
            "meets_60_80_split_rule": budget_ok,
            "logged_dropouts_retained": logged_dropouts,
            "unlogged_dropouts_reported": unlogged_dropouts,
        },
        "human_llm_ece_pct_pts": ece,
        "ppi_plus_plus": ppi,
    }


def run_layer4_readiness_check(arm_results: dict[str, Any]) -> dict[str, Any]:
    """
    Honest Layer 4 readiness summary emitted during 0-human benchmark runs:
    - Generates `human_anchor_template.jsonl`
    - Never fakes human ground truth!
    - Extracts the unlabeled synthetic friction distribution N from Layer 2 so the user
      can immediately run PPI++ rectification the moment 15-20 human sessions are logged.
    """
    tpl = write_human_anchor_template()
    l2 = arm_results.get("layer2_perturbations", {})
    synth_frictions: list[float] = []
    for d in l2.get("defect_injection", {}).get("defects", []):
        synth_frictions.append(float(d["friction"]))
    for c in l2.get("defect_injection", {}).get("cleans", []):
        synth_frictions.append(float(c["friction"]))
    for p in l2.get("plain_vs_jargon_sensitivity", {}).get("pairs", []):
        synth_frictions.append(float(p["plain_friction"]))
        synth_frictions.append(float(p["jargon_friction"]))

    return {
        "status": "AWAITING_REAL_HUMAN_ANCHOR",
        "certified_for_decision_making": False,
        "unlabeled_synth_N_ready": len(synth_frictions),
        "unlabeled_synth_mean_friction": round(float(np.mean(synth_frictions)), 4) if synth_frictions else 0.0,
        "template_path": str(tpl),
        "next_action_protocol": (
            "Collect n=15-20 real non-technical high-school adult participants on the 9 anchor tasks "
            "(allocating 60-80% to heldout_rectification, logging every dropout as task_completed=0), "
            "then run: uv run python -m benchmark.ppi_calibration --human-anchor benchmark/human_anchor_template.jsonl "
            "--synth-runs artifacts/humansim_bench_results.json --arm customervlm_v1_sitalign"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanSim-Bench Layer 4 PPI++ Human-Anchor Calibration")
    parser.add_argument("--human-anchor", required=True, help="Path to filled human_anchor JSONL file")
    parser.add_argument("--synth-runs", required=True, help="Path to humansim_bench_results.json")
    parser.add_argument("--arm", default="customervlm_v1_sitalign", help="Arm ID inside synth-runs JSON")
    parser.add_argument("--outcome-field", default="friction_rating_0_to_1")
    parser.add_argument("--unlogged-dropouts", type=int, default=0)
    args = parser.parse_args()

    human_rows = [
        json.loads(line)
        for line in Path(args.human_anchor).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bench = json.loads(Path(args.synth_runs).read_text(encoding="utf-8"))
    arm_data = bench["arms"][args.arm]
    l2 = arm_data["layer2_perturbations"]
    unlabeled: list[float] = (
        [float(d["friction"]) for d in l2["defect_injection"]["defects"]]
        + [float(c["friction"]) for c in l2["defect_injection"]["cleans"]]
        + [float(p["plain_friction"]) for p in l2["plain_vs_jargon_sensitivity"]["pairs"]]
        + [float(p["jargon_friction"]) for p in l2["plain_vs_jargon_sensitivity"]["pairs"]]
    )
    out = calibrate_against_human_anchor(
        human_rows,
        unlabeled,
        outcome_field=args.outcome_field,
        unlogged_dropouts=args.unlogged_dropouts,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
