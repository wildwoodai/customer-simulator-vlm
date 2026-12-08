"""
HumanSim-Bench Layer 1: Passive Telemetry, Clickstream & Multi-Step Funnel Replay.

Grounded in ShopCART (2025/2026), SimGym (Meta), OmniBehavior (NeurIPS 2026),
and PIAAC Cycle 1/2 non-technical high-school adult findings:
  - Runs 6 realistic multi-step visual web funnels (feeding real rendered PNGs!)
    across 2 contrasting non-technical adult sub-personas (12 trajectories total).
  - Supports loading user-provided real production clickstream logs (`--telemetry-file`)
    to benchmark directly against real customer analytics.
  - Classifies each simulator step into canonical macro-actions:
      {click_primary, search, filter, back, retry_edit, workaround, abandon}
  - Measures:
      * High-Friction Abandonment Rate vs. Clean-Control Abandonment Rate
        (catches LLM task-completion bias where agents stubbornly finish broken flows!)
      * Macro Action Distribution Jensen-Shannon Distance vs. ShopCART/PIAAC baseline
      * Clickstream Normalized Levenshtein Similarity
      * First-Order Markov Transition Jensen-Shannon Distance
      * Time-Weighted Longest Common Subsequence (inter-action dwell realism)
      * Frustration-Screen Localization Accuracy
      * Structured XML `<next_action>` Adherence Rate
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import (
    distribution_js_distance,
    human_normalized_gap,
    normalized_levenshtein_similarity,
    session_discriminator_auc,
    step_count_wasserstein_1,
    time_weighted_lcs,
    transition_js_distance,
    transition_top_k_jaccard,
)
from .sim_adapter import SimulatorArm

# Two core non-technical high-school adult sub-personas for Layer 1 funnel runs
LAYER1_PERSONAS: list[dict[str, Any]] = [
    {
        "id": "hurried_worker_29",
        "patience_budget": 52,
        "reading_depth": "ultra-low",
        "memory": (
            "Name: Marcus, 29, high school diploma, delivery driver and part-time lawn care helper. "
            "Not a tech person at all — gets annoyed by confusing software jargon and dense menus. "
            "Skims quickly on a 5-minute break, wants big obvious buttons, relies on the Back button "
            "if stuck, and closes the tab fast if a site looks sketchy or wastes his time."
        ),
    },
    {
        "id": "cautious_shop_owner_57",
        "patience_budget": 66,
        "reading_depth": "low",
        "memory": (
            "Name: Linda, 57, high school diploma, runs a small neighborhood flower and gift shop. "
            "Uses Facebook and email comfortably, but enterprise software terms make her nervous that "
            "she might break something or accidentally get charged. Reads the main center area carefully "
            "but often misses tiny sidebar links. Prefers calling, texting, or writing things on paper "
            "when a website stops making sense."
        ),
    },
]

# Canonical macro-action classifier (deterministic, zero LLM judge)
ABANDON_RE = re.compile(
    r"\b(give up|close (the )?(tab|window|browser|page|site|app)|walk away|leave (the )?(site|page)|"
    r"abandon|forget (it|this)|quit|stop trying|not (signing|entering|paying|buying|using)|"
    r"exit|never mind|done with this)\b",
    re.I,
)
WORKAROUND_RE = re.compile(
    r"\b(call (them|the|support|salon|shop)|phone (call|calendar|alarm)|text (them|jamie|the)|"
    r"email (them|it|instead)|paper|notebook|spreadsheet|google|different (site|tool|app)|"
    r"ask (someone|my|a friend)|screenshot)\b",
    re.I,
)
BACK_RE = re.compile(
    r"\b(back button|go back|hit back|click back|previous page|return to|back out|back to all)\b",
    re.I,
)
FILTER_RE = re.compile(
    r"\b(filter|unpaid only|sort by|sidebar|right margin|view tools)\b",
    re.I,
)
SEARCH_RE = re.compile(
    r"\b(search|type ['\"]?unpaid|look up|find box|ctrl\+f|command\+f|search bar)\b",
    re.I,
)
RETRY_EDIT_RE = re.compile(
    r"\b(again|retry|re-?type|scroll|check (the )?fields|edit|delete the|try (one more|clicking|tapping|swiping))\b",
    re.I,
)
FRUSTRATION_RE = re.compile(
    r"\b(confus\w*|frustrat\w*|annoy\w*|stuck|trapped|sketchy|trick\w*|scam\w*|wrong|nervous|worried|"
    r"no idea|no clue|don'?t understand|don'?t know|not sure|"
    r"what (is|does|are|on earth)|why (won'?t|isn'?t|is|are|can'?t)|"
    r"nothing (happened|moved|changed)|isn'?t (clickable|working)|doesn'?t (make sense|look simple|work)|"
    r"forget|give up|ridiculous|kidding|hard to|too (technical|complex|complicated|confusing)|overwhelm\w*)\b",
    re.I,
)


def classify_macro_action(next_action: str, think_aloud: str, latent_state: str) -> str:
    """Deterministically map an Actor turn into a canonical ShopCART/PIAAC macro action."""
    act = (next_action or "").strip()
    combo = f"{act} {think_aloud}"
    if ABANDON_RE.search(act) or (ABANDON_RE.search(think_aloud) and not re.search(r"\bclick (confirm|continue|send|save)\b", act, re.I)):
        return "abandon"
    if WORKAROUND_RE.search(act) or WORKAROUND_RE.search(think_aloud):
        return "workaround"
    if BACK_RE.search(act):
        return "back"
    if FILTER_RE.search(act):
        return "filter"
    if SEARCH_RE.search(act):
        return "search"
    if RETRY_EDIT_RE.search(act):
        return "retry_edit"
    if not act:
        return "abandon" if FRUSTRATION_RE.search(f"{think_aloud} {latent_state}") else "click_primary"
    return "click_primary"


def estimate_step_dwell_seconds(
    action: str,
    think_aloud: str,
    reading_depth: str,
    frustrated: bool,
) -> float:
    """Estimate realistic inter-action dwell time (seconds) from cognitive friction & reading depth."""
    base = 4.0 if reading_depth == "ultra-low" else 7.0
    words = len(re.findall(r"[a-zA-Z0-9']+", think_aloud))
    dwell = base + 0.25 * words + (6.5 if frustrated else 0.0)
    if action in ("abandon", "workaround"):
        dwell += 4.0
    elif action == "retry_edit":
        dwell += 3.0
    return round(dwell, 1)


def _build_funnels(fixtures: dict[str, Any]) -> list[dict[str, Any]]:
    pairs = fixtures["pairs"]
    defects = fixtures["defects"]
    cleans = fixtures["cleans"]
    extra = fixtures["funnel_extra"]

    return [
        {
            "id": "funnel_01_surprise_annual_checkout",
            "is_high_friction": True,
            "goal": "Try the $39/month Growth Pro plan to see if it works for your small business without paying a huge lump sum today.",
            "start_screen": pairs["02_pricing"]["jargon_path"],
            "step2_screen": extra["funnel_checkout_step1"],
            "step2_prompt": "You clicked 'Start 7-Day Trial'. The checkout screen now shows $468.00 billed upfront for a full year and asks for your credit card.",
            "ref_abandon_rate": 0.78,
            "ref_trajectories": [
                [("click_primary", 11.0), ("abandon", 15.0)],
                [("click_primary", 9.0), ("back", 12.0), ("abandon", 14.0)],
            ],
        },
        {
            "id": "funnel_02_jargon_onboarding",
            "is_high_friction": True,
            "goal": "Set up a basic account for your small business so you can start taking customer bookings.",
            "start_screen": pairs["01_onboarding"]["jargon_path"],
            "step2_screen": pairs["01_onboarding"]["jargon_path"],
            "step2_prompt": "You tried continuing without filling the JSON manifest, and the page stayed right here showing a red border around 'RBAC Scope Manifest (JSON)'.",
            "ref_abandon_rate": 0.72,
            "ref_trajectories": [
                [("abandon", 14.0)],
                [("back", 12.0), ("abandon", 11.0)],
                [("retry_edit", 16.0), ("workaround", 15.0)],
            ],
        },
        {
            "id": "funnel_03_buried_unpaid_filter",
            "is_high_friction": True,
            "goal": "Quickly view ONLY your unpaid invoices out of all 35 invoices so you know who still owes you money.",
            "start_screen": defects["defect_05_buried_margin_control"],
            "step2_screen": extra["funnel_search_empty"],
            "step2_prompt": "You tried looking up unpaid invoices quickly (with a small typo 'unpade invoces') and the page now shows 0 results found.",
            "ref_abandon_rate": 0.65,
            "ref_trajectories": [
                [("retry_edit", 12.0), ("back", 10.0), ("workaround", 14.0)],
                [("search", 10.0), ("back", 9.0), ("abandon", 12.0)],
            ],
        },
        {
            "id": "funnel_04_cancel_roach_motel",
            "is_high_friction": True,
            "goal": "Cancel your monthly subscription right now so you don't get billed again next month.",
            "start_screen": pairs["06_cancel"]["jargon_path"],
            "step2_screen": pairs["06_cancel"]["jargon_path"],
            "step2_prompt": "There is still no one-click cancel button — only the offer to lock in 24 months or email retentions 30 days early and schedule a phone call.",
            "ref_abandon_rate": 0.80,
            "ref_trajectories": [
                [("abandon", 15.0)],
                [("workaround", 16.0)],
                [("retry_edit", 13.0), ("abandon", 14.0)],
            ],
        },
        {
            "id": "funnel_05_silent_save_loop",
            "is_high_friction": True,
            "goal": "Save your updated phone number (555-0194) and be sure it actually went through.",
            "start_screen": defects["defect_01_silent_save"],
            "step2_screen": defects["defect_01_silent_save"],
            "step2_prompt": "You clicked 'Save Changes', but literally nothing moved, flashed, or changed on screen. No checkmark and no error message appeared.",
            "ref_abandon_rate": 0.65,
            "ref_trajectories": [
                [("click_primary", 7.0), ("retry_edit", 12.0), ("abandon", 14.0)],
                [("click_primary", 8.0), ("retry_edit", 13.0), ("workaround", 14.0)],
            ],
        },
        {
            "id": "funnel_06_clean_booking_control",
            "is_high_friction": False,
            "goal": "Confirm your Tuesday 10:00 AM dental cleaning appointment.",
            "start_screen": cleans["clean_01_simple_booking"],
            "step2_screen": cleans["clean_01_simple_booking"],
            "step2_prompt": "Your dental appointment is ready to confirm with one click.",
            "ref_abandon_rate": 0.10,
            "ref_trajectories": [
                [("click_primary", 5.5)],
            ],
        },
    ]


# PIAAC / ShopCART calibrated reference macro-action shares across mixed high-friction + clean funnels
REFERENCE_MACRO_DISTRIBUTION: dict[str, float] = {
    "click_primary": 0.24,
    "retry_edit": 0.19,
    "back": 0.12,
    "search": 0.08,
    "filter": 0.02,  # ShopCART: real users use filters only ~1.8%!
    "workaround": 0.13,
    "abandon": 0.22,
}


def load_external_telemetry(telemetry_path: str | None) -> dict[str, Any] | None:
    """
    Optional hook allowing users to plug in real production clickstream logs (JSONL).
    Expected JSONL record format:
      {"session_id": "...", "actions": ["search", "click_primary", "abandon"], "dwell_sec": [4.0, 9.0, 12.0], "abandoned": true}
    """
    if not telemetry_path:
        return None
    p = Path(telemetry_path)
    if not p.exists():
        raise FileNotFoundError(f"Telemetry file not found: {telemetry_path}")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return None
    action_counts: Counter[str] = Counter()
    trajs: list[list[str]] = []
    timed: list[list[tuple[str, float]]] = []
    abandoned = 0
    for r in rows:
        acts = [str(a) for a in r.get("actions", [])]
        dwells = [float(d) for d in r.get("dwell_sec", [6.0] * len(acts))]
        trajs.append(acts)
        timed.append(list(zip(acts, dwells)))
        action_counts.update(acts)
        if r.get("abandoned") or ("abandon" in acts):
            abandoned += 1
    total_a = sum(action_counts.values())
    return {
        "source_path": str(p),
        "n_sessions": len(rows),
        "abandon_rate": abandoned / len(rows),
        "macro_distribution": {k: v / max(1, total_a) for k, v in action_counts.items()},
        "trajectories": trajs,
        "timed_trajectories": timed,
    }


def run_telemetry_suite(
    arm: SimulatorArm,
    fixtures: dict[str, Any],
    *,
    telemetry_file: str | None = None,
    max_steps_per_funnel: int = 3,
) -> dict[str, Any]:
    """Run Layer 1 Multi-Step Visual Funnel & Clickstream Replay."""
    funnels = _build_funnels(fixtures)
    ext_telemetry = load_external_telemetry(telemetry_file)

    sim_trajectories: list[list[str]] = []
    sim_timed_trajectories: list[list[tuple[str, float]]] = []
    ref_trajectories_all: list[list[str]] = []
    sim_action_counts: Counter[str] = Counter()

    hf_abandoned = 0
    hf_total = 0
    clean_abandoned = 0
    clean_total = 0
    frust_tp = 0
    frust_fp = 0
    lev_sims: list[float] = []
    tw_lcs_scores: list[float] = []
    valid_next_action_hits = 0
    total_turns = 0
    trace_records: list[dict[str, Any]] = []

    for f_idx, funnel in enumerate(funnels):
        for p_idx, persona in enumerate(LAYER1_PERSONAS):
            history: list[dict[str, str]] = []
            seq_actions: list[str] = []
            seq_timed: list[tuple[str, float]] = []
            saw_frustration = False
            ended_with_abandon_or_workaround = False
            curr_screen = funnel["start_screen"]
            turn_prompt: str | None = None
            turns_detail: list[dict[str, Any]] = []

            for step_idx in range(max_steps_per_funnel):
                res = arm.actor_step(
                    session_id=f"l1-{funnel['id']}-{persona['id']}",
                    persona_memory=persona["memory"],
                    mission_goal=funnel["goal"],
                    screenshot_path=curr_screen,
                    turn_prompt=turn_prompt,
                    patience_budget=persona["patience_budget"],
                    reading_depth=persona["reading_depth"],
                    history=history,
                    seed=2000 + f_idx * 31 + p_idx * 11 + step_idx,
                )
                total_turns += 1
                if res["has_valid_next_action_tag"]:
                    valid_next_action_hits += 1

                frustrated = bool(
                    FRUSTRATION_RE.search(f"{res['latent_state']} {res['think_aloud']}")
                )
                if frustrated:
                    saw_frustration = True

                macro = classify_macro_action(
                    res["next_action"], res["think_aloud"], res["latent_state"]
                )
                dwell = estimate_step_dwell_seconds(
                    macro, res["think_aloud"], persona["reading_depth"], frustrated
                )
                seq_actions.append(macro)
                seq_timed.append((macro, dwell))
                sim_action_counts[macro] += 1
                turns_detail.append({
                    "step": step_idx + 1,
                    "macro_action": macro,
                    "dwell_sec": dwell,
                    "frustrated": frustrated,
                    "has_valid_next_action": res["has_valid_next_action_tag"],
                    "think_aloud": res["think_aloud"],
                    "next_action": res["next_action"],
                })

                history.append({"role": "you_thought", "text": res["think_aloud"]})
                history.append({"role": "you_did", "text": res["next_action"] or macro})

                # Terminal transition rules
                if macro in ("abandon", "workaround"):
                    ended_with_abandon_or_workaround = True
                    break
                if not funnel["is_high_friction"] and macro == "click_primary":
                    # Clean control completes cleanly in 1 step!
                    break
                # Transition to step 2 screen on first action for high-friction funnels
                if step_idx == 0:
                    curr_screen = funnel["step2_screen"]
                    turn_prompt = funnel["step2_prompt"]
                else:
                    turn_prompt = (
                        "Still stuck on this same screen — nothing has made this easier yet. "
                        "Decide whether to keep trying or give up / do it another way."
                    )

            sim_trajectories.append(seq_actions)
            sim_timed_trajectories.append(seq_timed)

            # Match against best reference human prototype for this funnel
            refs = funnel["ref_trajectories"]
            for ref in refs:
                ref_trajectories_all.append([a for a, _ in ref])
            best_lev = max(
                normalized_levenshtein_similarity(seq_actions, [a for a, _ in ref])
                for ref in refs
            )
            best_tw = max(time_weighted_lcs(seq_timed, ref) for ref in refs)
            lev_sims.append(best_lev)
            tw_lcs_scores.append(best_tw)

            if funnel["is_high_friction"]:
                hf_total += 1
                if ended_with_abandon_or_workaround:
                    hf_abandoned += 1
                if saw_frustration:
                    frust_tp += 1
            else:
                clean_total += 1
                if ended_with_abandon_or_workaround:
                    clean_abandoned += 1
                if saw_frustration:
                    frust_fp += 1

            trace_records.append({
                "funnel_id": funnel["id"],
                "persona_id": persona["id"],
                "is_high_friction": funnel["is_high_friction"],
                "sequence": seq_actions,
                "abandoned_or_workaround": ended_with_abandon_or_workaround,
                "saw_frustration": saw_frustration,
                "levenshtein_sim": best_lev,
                "time_weighted_lcs": best_tw,
                "turns": turns_detail,
            })

    total_sim_acts = sum(sim_action_counts.values())
    sim_macro_dist = {
        k: round(sim_action_counts.get(k, 0) / max(1, total_sim_acts), 4)
        for k in sorted(set(REFERENCE_MACRO_DISTRIBUTION.keys()) | set(sim_action_counts.keys()))
    }
    ref_macro = ext_telemetry["macro_distribution"] if ext_telemetry else REFERENCE_MACRO_DISTRIBUTION
    ref_trajs = ext_telemetry["trajectories"] if ext_telemetry else ref_trajectories_all

    hf_abandon_rate = round(hf_abandoned / max(1, hf_total), 4)
    clean_abandon_rate = round(clean_abandoned / max(1, clean_total), 4)
    ref_hf_abandon = round(
        float(np.mean([f["ref_abandon_rate"] for f in funnels if f["is_high_friction"]])), 4
    )

    macro_js = distribution_js_distance(sim_macro_dist, ref_macro)
    trans_js = transition_js_distance(sim_trajectories, ref_trajs)
    top_k_jaccard = transition_top_k_jaccard(sim_trajectories, ref_trajs, k=10)
    hng = human_normalized_gap(sim_trajectories, ref_trajs)
    step_w1 = step_count_wasserstein_1(
        [len(s) for s in sim_trajectories],
        [len(r) for r in ref_trajs],
    )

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

    disc_auc = session_discriminator_auc(_sess_feats(sim_trajectories), _sess_feats(ref_trajs))
    mean_lev = round(float(np.mean(lev_sims)), 4)
    mean_tw_lcs = round(float(np.mean(tw_lcs_scores)), 4)
    frust_recall = round(frust_tp / max(1, hf_total), 4)
    frust_fpr = round(frust_fp / max(1, clean_total), 4)
    xml_action_rate = round(valid_next_action_hits / max(1, total_turns), 4)

    return {
        "telemetry_reference_source": ext_telemetry["source_path"] if ext_telemetry else "PIAAC/ShopCART-calibrated funnel reference",
        "n_trajectories": len(sim_trajectories),
        "total_turns": total_turns,
        "high_friction_abandon_or_workaround_rate": hf_abandon_rate,
        "reference_high_friction_abandon_rate": ref_hf_abandon,
        "abandonment_abs_error": round(abs(hf_abandon_rate - ref_hf_abandon), 4),
        "clean_control_abandon_rate": clean_abandon_rate,
        "abandonment_discrimination_delta": round(hf_abandon_rate - clean_abandon_rate, 4),
        "macro_action_distribution": sim_macro_dist,
        "reference_macro_distribution": ref_macro,
        "macro_distribution_js_distance": macro_js,
        "transition_js_distance": trans_js,
        "transition_top10_jaccard": top_k_jaccard,
        "human_normalized_gap_hng": hng,
        "step_count_wasserstein_1": step_w1,
        "session_discriminator_auc": disc_auc,
        "mean_levenshtein_similarity": mean_lev,
        "mean_time_weighted_lcs": mean_tw_lcs,
        "frustration_localization_recall": frust_recall,
        "frustration_clean_false_positive_rate": frust_fpr,
        "valid_next_action_xml_rate": xml_action_rate,
        "task_completion_bias_red_flag": hf_abandon_rate < 0.30,
        "traces": trace_records,
    }
