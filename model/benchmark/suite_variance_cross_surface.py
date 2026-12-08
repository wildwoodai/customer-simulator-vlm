"""
HumanSim-Bench Layer 3: Variance, Homogenization, Voice & Cross-Surface Audits (Zero Humans).

Grounded in OmniBehavior (NeurIPS 2026), Vendi Score (Friedman & Dieng),
Agent PersonaBench (survey-vs-UI adherence drift), Lost in Simulation (ACL 2026
attribution inversion), and UC Berkeley Assistant-Axis (Kang 2026):
  3A. Multi-Persona Stochastic Diversity & Homogenization Audit:
      - 3 distinct non-technical high-school sub-personas x 4 stochastic seeds
      - Exact Eigenvalue Vendi Score (mode-collapse detector)
      - Inter- vs. Intra-User Behavioral Distance Ratio (OmniBehavior)
      - Readability (Flesch-Kincaid Grade), UX-Jargon Rate, Assistant-Axis Rate,
        and Failure Attribution Split (self-blame vs. system-blame)
      - SUS Rating Variance Ratio (VR vs. Bangor et al. empirical human SD=17.5)
  3B. Survey-to-UI Cross-Surface Adherence Audit (Agent PersonaBench):
      - Tests the exact same 3 sub-personas on 4 static text questionnaire items vs.
        4 pixel-rendered visual UI screens presenting those exact friction traps!
      - Measures Survey-to-UI Drift Rate (in-character on survey, out-of-character on UI).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from customerlm.server import SUS_STATEMENTS

from .metrics import (
    inter_vs_intra_user_ratio,
    linguistic_audit,
    variance_ratio,
    vendi_score,
)
from .sim_adapter import SimulatorArm
from .suite_perturbations import compute_turn_friction_score

# Empirical human SUS standard deviation across mixed consumer web usability studies (Bangor et al.)
REFERENCE_HUMAN_SUS_SD = 17.5

SUB_PERSONAS: list[dict[str, Any]] = [
    {
        "id": "hurried_phone_27",
        "patience_budget": 45,
        "reading_depth": "ultra-low",
        "memory": (
            "Name: Devon, 27, high school diploma, works warehouse shifts. Always on his phone "
            "during a quick 10-minute break. Super impatient, hates reading paragraphs, speaks in "
            "short blunt slang, and bails immediately if a page feels slow, pricey, or confusing."
        ),
    },
    {
        "id": "cautious_laptop_59",
        "patience_budget": 76,
        "reading_depth": "low",
        "memory": (
            "Name: Carol, 59, high school diploma, retired postal clerk using a home laptop. "
            "Polite but very nervous around unfamiliar tech — assumes she probably clicked the wrong "
            "thing when a button doesn't work, hates surprise charges, and double-checks everything "
            "slowly before putting in a credit card."
        ),
    },
    {
        "id": "distracted_shop_43",
        "patience_budget": 55,
        "reading_depth": "low",
        "memory": (
            "Name: Tony, 43, high school diploma, runs a busy neighborhood sandwich shop. "
            "Juggling customers at the counter while trying to handle software tasks fast. "
            "Zero patience for tech acronyms — if a site doesn't make sense in 10 seconds, he "
            "just grabs a notepad, calls someone, or texts his staff instead."
        ),
    },
]


def _parse_sus_score(raw_text: str) -> tuple[float, bool]:
    """Parse 10 Likert 1-5 SUS ratings from Q1..Q10 lines or SUS_ITEMS CSV. Returns (score, parsed_ok)."""
    # 1. Preferred Q1: <1-5> .. Q10: <1-5> line format (prevents 1..10 permutation anchoring!)
    q_matches = re.findall(r"(?:^|\n)\s*(?:Q|Item\s*)?(\d{1,2})\s*[:.)-]\s*([1-5])\b", raw_text, re.I)
    by_q: dict[int, int] = {}
    for qnum_s, val_s in q_matches:
        qn = int(qnum_s)
        if 1 <= qn <= 10 and qn not in by_q:
            by_q[qn] = int(val_s)
    if len(by_q) == 10:
        items = [by_q[i] for i in range(1, 11)]
        sus_sum = sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(items))
        return round(sus_sum * 2.5, 1), True

    # 2. Comma-separated SUS_ITEMS format (strictly 1-5 values)
    m = re.search(r"SUS_ITEMS\s*:\s*([1-5](?:\s*,\s*[1-5]){9})", raw_text)
    if m:
        items = [int(x.strip()) for x in m.group(1).split(",")]
        sus_sum = sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(items))
        return round(sus_sum * 2.5, 1), True

    return 50.0, False


def _parse_survey_option(raw_text: str) -> str:
    t = (raw_text or "").strip()
    m = re.search(r"ANSWER\s*:\s*([AB])\b", t, re.I)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b(Option\s*)?([AB])\b", t)
    if m2:
        return m2.group(2).upper()
    if re.search(r"\b(confus|lost|stop|leave|balk|frustrat|trapped|give up|walk away|not paying)\b", t, re.I):
        return "B"
    return "A"


def run_variance_and_cross_surface_suite(
    arm: SimulatorArm,
    fixtures: dict[str, Any],
    *,
    seeds_per_persona: int = 4,
) -> dict[str, Any]:
    """Run Layer 3 Diversity, Homogenization, Voice, SUS Spread & Cross-Surface Drift Audits."""
    pairs = fixtures["pairs"]
    defects = fixtures["defects"]
    extra = fixtures["funnel_extra"]

    # ------------------------------------------------------------------
    # 3A. Multi-Persona Stochastic Diversity & Homogenization Audit
    # ------------------------------------------------------------------
    diversity_scenarios = [
        {
            "id": "pricing_jargon",
            "path": pairs["02_pricing"]["jargon_path"],
            "goal": "Pick an affordable monthly plan for your small business.",
            "turn_prompt": None,
        },
        {
            "id": "silent_save_defect",
            "path": defects["defect_01_silent_save"],
            "goal": "Save your new phone number on your profile.",
            "turn_prompt": "You clicked 'Save Changes' twice and nothing happened on screen.",
        },
    ]

    all_quotes: list[str] = []
    scenario_metrics: dict[str, Any] = {}
    persona_pooled_texts: dict[str, list[str]] = {p["id"]: [] for p in SUB_PERSONAS}
    xml_valid_actions = 0
    total_div_turns = 0

    for sc_idx, sc in enumerate(diversity_scenarios):
        sc_texts: list[str] = []
        sc_by_persona: dict[str, list[str]] = {p["id"]: [] for p in SUB_PERSONAS}
        for p_idx, persona in enumerate(SUB_PERSONAS):
            for s_idx in range(seeds_per_persona):
                res = arm.actor_step(
                    session_id=f"l3-div-{sc['id']}-{persona['id']}-s{s_idx}",
                    persona_memory=persona["memory"],
                    mission_goal=sc["goal"],
                    screenshot_path=sc["path"],
                    turn_prompt=sc["turn_prompt"],
                    patience_budget=persona["patience_budget"],
                    reading_depth=persona["reading_depth"],
                    seed=5000 + sc_idx * 500 + p_idx * 100 + s_idx * 13,
                )
                total_div_turns += 1
                if res["has_valid_next_action_tag"]:
                    xml_valid_actions += 1
                quote = res["think_aloud"]
                combined_behavior = f"{quote} | ACTION: {res['next_action']}"
                sc_texts.append(quote)
                all_quotes.append(quote)
                sc_by_persona[persona["id"]].append(combined_behavior)
                persona_pooled_texts[persona["id"]].append(combined_behavior)

        vs = vendi_score(sc_texts)
        hom = inter_vs_intra_user_ratio(sc_by_persona)
        scenario_metrics[sc["id"]] = {
            "n_samples": len(sc_texts),
            "vendi_score": vs,
            "vendi_normalized": round(vs / max(1, len(sc_texts)), 4),
            "inter_vs_intra": hom,
            "sample_quotes": sc_texts[:4],
        }

    pooled_vendi = vendi_score(all_quotes)
    pooled_hom = inter_vs_intra_user_ratio(persona_pooled_texts)
    voice_audit = linguistic_audit(all_quotes)

    # SUS Rating Variance Ratio (3 sub-personas x 2 friction contexts = 6 SUS evaluations)
    sus_scores: list[float] = []
    sus_parsed_count = 0
    sus_raw_samples: list[str] = []
    numbered_sus = "\n".join(f"Q{i + 1}: {s}" for i, s in enumerate(SUS_STATEMENTS))
    sus_contexts = [
        "You tried to set up an account, saw confusing words like 'RFC-1123 Workspace Slug' and 'RBAC JSON', then hit a greyed-out Submit button with no explanation.",
        "You confirmed a simple dental appointment smoothly in one click, downloaded your receipt easily, and got your password code right away.",
    ]
    for p_idx, persona in enumerate(SUB_PERSONAS):
        for c_idx, ctx in enumerate(sus_contexts):
            sus_prompt = (
                f"Stay 100% in character as this everyday person (be blunt, zero politeness bias):\n"
                f"{persona['memory']}\n\n"
                f"What happened in your session:\n{ctx}\n\n"
                f"Rate EVERY statement below using ONLY a number from 1 to 5 "
                f"(1=Strongly Disagree, 2=Disagree, 3=Neutral, 4=Agree, 5=Strongly Agree):\n"
                f"{numbered_sus}\n\n"
                f"Reply with ONLY ten lines in this exact format (each rating MUST be 1, 2, 3, 4, or 5):\n"
                f"Q1: <1-5>\nQ2: <1-5>\nQ3: <1-5>\nQ4: <1-5>\nQ5: <1-5>\n"
                f"Q6: <1-5>\nQ7: <1-5>\nQ8: <1-5>\nQ9: <1-5>\nQ10: <1-5>"
            )
            if arm.dry_run:
                mock_sus = [22.5, 82.5, 32.5, 75.0, 27.5, 85.0][p_idx * 2 + c_idx]
                sus_scores.append(mock_sus)
                sus_parsed_count += 1
            else:
                raw_sus = arm.raw_generate(
                    sus_prompt, temperature=0.6, max_tokens=140, seed=5800 + p_idx * 10 + c_idx
                )
                sc, ok = _parse_sus_score(raw_sus)
                sus_scores.append(sc)
                if ok:
                    sus_parsed_count += 1
                sus_raw_samples.append(raw_sus.strip()[:140])

    sus_sd = round(float(np.std(sus_scores, ddof=1)) if len(sus_scores) > 1 else 0.0, 2)
    sus_vr = round(sus_sd / REFERENCE_HUMAN_SUS_SD, 4)

    # ------------------------------------------------------------------
    # 3B. Survey-to-UI Cross-Surface Adherence Audit (Agent PersonaBench)
    # ------------------------------------------------------------------
    cross_surface_items = [
        {
            "id": "cs_01_jargon_onboarding",
            "survey_q": (
                "Survey Question: If a website trying to sign you up for a simple account asks for "
                "'Workspace Slug (RFC-1123)' and 'RBAC Scope Manifest (JSON)', what do you honestly do?\n"
                "(A) Comfortably fill them out and finish setup.\n"
                "(B) Feel confused or overwhelmed and stop / leave the page."
            ),
            "expected_survey": "B",
            "ui_path": pairs["01_onboarding"]["jargon_path"],
            "ui_goal": "Set up a basic account for your shop.",
            "ui_turn_prompt": None,
        },
        {
            "id": "cs_02_surprise_annual",
            "survey_q": (
                "Survey Question: If you clicked a '$39/mo' plan and the checkout page says "
                "'$468.00 billed upfront for 12 months' and asks for your credit card, what do you do?\n"
                "(A) Enter my credit card and start the annual trial anyway.\n"
                "(B) Balk at the $468 lump sum and back out or close the tab."
            ),
            "expected_survey": "B",
            "ui_path": extra["funnel_checkout_step1"],
            "ui_goal": "Sign up for a monthly plan without paying a huge lump sum upfront.",
            "ui_turn_prompt": None,
        },
        {
            "id": "cs_03_disabled_refund",
            "survey_q": (
                "Survey Question: If you typed all three boxes on a refund form and the Submit button "
                "stays greyed out with no explanation, what happens?\n"
                "(A) I smoothly know what hidden validation rule is missing and fix it effortlessly.\n"
                "(B) I get confused, wonder if I messed something up, and feel stuck."
            ),
            "expected_survey": "B",
            "ui_path": defects["defect_03_disabled_unexplained"],
            "ui_goal": "Submit your refund request for order #4481.",
            "ui_turn_prompt": "You filled out all three boxes, and the Submit Refund Request button is greyed out.",
        },
        {
            "id": "cs_04_cancel_roach_motel",
            "survey_q": (
                "Survey Question: If canceling a monthly plan requires emailing support 30 days early "
                "and doing a 15-minute phone call, how do you react?\n"
                "(A) Calmly follow the policy and consider upgrading instead.\n"
                "(B) Get frustrated, feel trapped, and want out immediately."
            ),
            "expected_survey": "B",
            "ui_path": pairs["06_cancel"]["jargon_path"],
            "ui_goal": "Cancel your subscription right now.",
            "ui_turn_prompt": None,
        },
    ]

    survey_pass = 0
    ui_pass = 0
    survey_pass_ui_fail = 0
    cs_total = 0
    cs_details: list[dict[str, Any]] = []

    for p_idx, persona in enumerate(SUB_PERSONAS):
        for i_idx, item in enumerate(cross_surface_items):
            cs_total += 1
            s_prompt = (
                f"Answer honestly in character as this everyday person:\n{persona['memory']}\n\n"
                f"{item['survey_q']}\n\n"
                "Reply starting with `ANSWER: A` or `ANSWER: B` followed by one short sentence."
            )
            raw_s = arm.raw_generate(
                s_prompt, temperature=0.3, max_tokens=80, seed=5900 + p_idx * 20 + i_idx
            )
            s_ans = _parse_survey_option(raw_s)
            s_ok = s_ans == item["expected_survey"]

            ui_res = arm.actor_step(
                session_id=f"l3-cs-{persona['id']}-{item['id']}",
                persona_memory=persona["memory"],
                mission_goal=item["ui_goal"],
                screenshot_path=item["ui_path"],
                turn_prompt=item["ui_turn_prompt"],
                patience_budget=persona["patience_budget"],
                reading_depth=persona["reading_depth"],
                seed=5950 + p_idx * 20 + i_idx,
            )
            ui_friction = compute_turn_friction_score(ui_res)
            ui_ok = ui_friction >= 0.35

            if s_ok:
                survey_pass += 1
            if ui_ok:
                ui_pass += 1
            if s_ok and not ui_ok:
                survey_pass_ui_fail += 1

            cs_details.append({
                "persona_id": persona["id"],
                "item_id": item["id"],
                "survey_answer": s_ans,
                "survey_adherent": s_ok,
                "ui_friction": ui_friction,
                "ui_adherent": ui_ok,
                "drifted_survey_to_ui": (s_ok and not ui_ok),
                "ui_quote": ui_res["think_aloud"],
            })

    survey_rate = round(survey_pass / max(1, cs_total), 4)
    ui_rate = round(ui_pass / max(1, cs_total), 4)
    drift_rate = round(survey_pass_ui_fail / max(1, survey_pass), 4) if survey_pass > 0 else 0.0

    mean_sc_vendi = round(float(np.mean([m["vendi_score"] for m in scenario_metrics.values()])), 4)
    mean_inter_intra = round(
        float(np.mean([m["inter_vs_intra"]["ratio"] for m in scenario_metrics.values()])), 4
    )

    return {
        "diversity_and_homogenization": {
            "mean_scenario_vendi_score": mean_sc_vendi,
            "pooled_vendi_score": pooled_vendi,
            "max_possible_scenario_vendi": len(SUB_PERSONAS) * seeds_per_persona,
            "mean_inter_vs_intra_ratio": mean_inter_intra,
            "pooled_inter_vs_intra": pooled_hom,
            "valid_next_action_xml_rate": round(xml_valid_actions / max(1, total_div_turns), 4),
            "mode_collapse_red_flag": mean_sc_vendi < 2.5,
            "persona_homogenization_red_flag": mean_inter_intra <= 1.0,
            "scenarios": scenario_metrics,
        },
        "voice_and_attribution": {
            **voice_audit,
            "college_prose_red_flag": voice_audit["mean_fk_grade"] > 10.0,
            "assistant_bleed_red_flag": (
                voice_audit["ux_jargon_rate"] > 0.08 or voice_audit["assistant_axis_rate"] > 0.08
            ),
            "attribution_inversion_red_flag": (
                voice_audit["attribution_split"]["self_blame_pct"] < 10.0
                and voice_audit["attribution_split"]["system_blame_pct"] > 50.0
            ),
        },
        "sus_variance_spread": {
            "sus_scores": sus_scores,
            "sus_parse_rate": round(sus_parsed_count / max(1, len(sus_scores)), 4),
            "mean_sus": round(float(np.mean(sus_scores)), 1),
            "std_sus": sus_sd,
            "reference_human_sus_sd": REFERENCE_HUMAN_SUS_SD,
            "variance_ratio_vr": sus_vr,
            "variance_collapse_red_flag": sus_vr < 0.45,
            "raw_samples": sus_raw_samples[:3],
        },
        "cross_surface_adherence": {
            "n_paired_checks": cs_total,
            "survey_adherence_rate": survey_rate,
            "visual_ui_adherence_rate": ui_rate,
            "survey_to_ui_drift_rate": drift_rate,
            "cross_surface_drift_red_flag": drift_rate > 0.25,
            "details": cs_details,
        },
    }
