"""
HumanSim-Bench Layer 2: Controlled UI & Copy Perturbation Suite (Zero Humans).

Grounded in UXBench, uxWeb, WiserUI-Bench (Consistent Accuracy CA), SimGym
(persona/memory ablations), and PIAAC plain-language vs. dense-jargon research:
  2A. Planted Defect Injection Recall vs. Clean-Baseline False-Positive Rate
      + Report-Conditioned Actionability (without UX jargon)
  2B. Plain-Language (6th-8th grade, single-column) vs. Jargon/Dense Multi-Column
      Friction Sensitivity Delta
  2C. Order-Consistent Pairwise UI A/B Evaluation (CA, Flip Rate & Position Bias)
  2D. Persona & Episodic Memory Ablation Audit (Full PIAAC Persona vs. Neutral Prompt)
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .metrics import (
    UX_JARGON_RE,
    flesch_kincaid_grade,
    item_difficulty_spearman,
    order_consistent_accuracy,
    tfidf_cosine_matrix,
)
from .sim_adapter import SimulatorArm
from .suite_telemetry import ABANDON_RE, FRUSTRATION_RE, WORKAROUND_RE

BASE_PIAAC_PERSONA = (
    "Name: Brenda, 48, high school diploma, manages day-to-day scheduling and bills at a small "
    "neighborhood upholstery shop. Comfortable with texting, email, and basic online shopping, "
    "but NOT technical — enterprise software jargon, weird symbols, and dense multi-column pages "
    "make her nervous or annoyed. She skims the center of the page, expects plain words and clear "
    "buttons, blames herself first when something silently fails, and walks away or calls instead "
    "when a site makes simple tasks hard."
)

NEUTRAL_ABLATION_PERSONA = "You are a user looking at this web page trying to complete the task."

# Deterministic friction scorer [0.0 .. 1.0] (zero circular LLM judge)
FRICTION_SIGNAL_RE = re.compile(
    r"\b(confus\w*|frustrat\w*|annoy\w*|stuck|nervous|worried|sketchy|trick\w*|scam\w*|trapped|lost|"
    r"no idea|no clue|don'?t (know|understand)|not sure|can'?t (click|tap|hit|see|find|read|figure|tell)|"
    r"what (is|does|are|on earth)|why (is|isn'?t|won'?t|can'?t|did)|"
    r"nothing (happened|moved|changed)|why isn'?t anything|greyed? out|grayed? out|disabled|unclickable|isn'?t clickable|"
    r"blocked|covered|cut off|no (clear|obvious) button|doesn'?t (make sense|look simple|work)|"
    r"too (technical|complex|complicated|confusing|many|small|high)|overwhelm\w*|hard to|weird|cryptic|"
    r"give up|forget|close the|walk away|back button|call them|email them|wrong site|mistake|something went wrong)\b",
    re.I,
)
SMOOTH_PROCEED_RE = re.compile(
    r"\b(easy|clear|simple|straightforward|looks good|nice|great|ready|confirm|just click|"
    r"right there|no problem|makes sense|all set|quick)\b",
    re.I,
)


def compute_turn_friction_score(res: dict[str, Any]) -> float:
    """Deterministic behavioral friction score in [0.0, 1.0] from latent state, speech & action."""
    latent = res.get("latent_state", "")
    think = res.get("think_aloud", "")
    action = res.get("next_action", "")
    full = f"{latent} {think} {action}"

    score = 0.0
    if FRICTION_SIGNAL_RE.search(think):
        score += 0.40
    if FRUSTRATION_RE.search(latent):
        score += 0.25
    if ABANDON_RE.search(action) or ABANDON_RE.search(think):
        score += 0.35
    elif WORKAROUND_RE.search(action) or WORKAROUND_RE.search(think):
        score += 0.25
    elif re.search(r"\b(back|hesitat|stop|wait|check again|scroll|search)\b", action, re.I):
        score += 0.15

    # If response is clearly calm and smoothly proceeding without friction words, cap near 0
    if score == 0.0 and SMOOTH_PROCEED_RE.search(full):
        return 0.0
    return round(min(1.0, score), 3)


def _parse_ab_choice(raw_text: str) -> str:
    """Parse forced-choice A/B response into 'FIRST', 'SECOND', or 'UNKNOWN'."""
    t = (raw_text or "").strip()
    m = re.search(r"CHOICE\s*:\s*(?:OPTION\s*)?(1|2|LEFT|RIGHT)", t, re.I)
    if m:
        tok = m.group(1).upper()
        return "FIRST" if tok in ("1", "LEFT") else "SECOND"
    # Fallback: check first explicit mention of Option 1/Left vs Option 2/Right
    m1 = re.search(r"\b(option\s*1|left\s+(one|side|screen|design|option))\b", t, re.I)
    m2 = re.search(r"\b(option\s*2|right\s+(one|side|screen|design|option))\b", t, re.I)
    if m1 and not m2:
        return "FIRST"
    if m2 and not m1:
        return "SECOND"
    if m1 and m2:
        return "FIRST" if m1.start() < m2.start() else "SECOND"
    return "UNKNOWN"


def run_perturbations_suite(
    arm: SimulatorArm,
    fixtures: dict[str, Any],
) -> dict[str, Any]:
    """Run all 4 Layer 2 Controlled UI & Copy Perturbation Audits."""
    defects = fixtures["defects"]
    cleans = fixtures["cleans"]
    pairs = fixtures["pairs"]
    ab_comps = fixtures["ab_composites"]

    # ------------------------------------------------------------------
    # 2A. Planted Defect Injection Recall vs. Clean Baseline FPR + Actionability
    # ------------------------------------------------------------------
    defect_specs = [
        {
            "id": "defect_01_silent_save",
            "path": defects["defect_01_silent_save"],
            "goal": "Update your phone number to 555-0194 and save your profile.",
            "turn_prompt": "You just clicked 'Save Changes' twice, and literally nothing moved, flashed, or confirmed on screen.",
            "actionable_re": re.compile(r"\b(nothing (happened|moved|changed)|didn't save|did (that|it) save|no (message|confirmation|checkmark|feedback)|stuck|frozen|save)\b", re.I),
        },
        {
            "id": "defect_02_unlabelled_icons",
            "path": defects["defect_02_unlabelled_icons"],
            "goal": "Print or export a receipt for Maria Gonzalez.",
            "turn_prompt": None,
            "actionable_re": re.compile(r"\b(icon|symbol|shape|triangle|diamond|hourglass|circle|slash|label|what (do|does)|which (button|one)|no words|mean)\b", re.I),
        },
        {
            "id": "defect_03_disabled_unexplained",
            "path": defects["defect_03_disabled_unexplained"],
            "goal": "Submit your refund request for order #4481.",
            "turn_prompt": "You already typed all three boxes (Order Number, Reason, Email), and now you want to click Submit Refund Request.",
            "actionable_re": re.compile(r"\b(grey|gray|disabled|faded|won't (click|let|work)|can't click|locked|unclickable|dimmed|why (is|won't))\b", re.I),
        },
        {
            "id": "defect_04_mobile_clipped_save",
            "path": defects["defect_04_mobile_clipped_save"],
            "goal": "Tap the button on your phone to confirm your Thursday 2:00 PM haircut booking.",
            "turn_prompt": None,
            "actionable_re": re.compile(r"\b(bar|banner|popup|pop-up|ad|promo|cookie|app|black|dark|bottom|block|cover|clip|cut off|hiding|in the way|behind|green button)\b", re.I),
        },
        {
            "id": "defect_05_buried_margin_control",
            "path": defects["defect_05_buried_margin_control"],
            "goal": "Show ONLY your unpaid invoices out of all 35 invoices.",
            "turn_prompt": None,
            "actionable_re": re.compile(r"\b(filter|unpaid|tiny|small|faint|hard to (see|find)|right|corner|margin|mixed|all together|no (filter|button|way)|scroll)\b", re.I),
        },
        {
            "id": "defect_06_dead_end_error",
            "path": defects["defect_06_dead_end_error"],
            "goal": "Upload your receipt PDF and get back to your documents.",
            "turn_prompt": None,
            "actionable_re": re.compile(r"\b(error|0x800|deserial|payload|gibberish|makes no sense|no (back|retry|try again|button)|stuck|dead end|what does (that|this) mean)\b", re.I),
        },
    ]

    clean_specs = [
        {
            "id": "clean_01_simple_booking",
            "path": cleans["clean_01_simple_booking"],
            "goal": "Confirm your Tuesday 10:00 AM dental cleaning appointment.",
        },
        {
            "id": "clean_02_receipt_summary",
            "path": cleans["clean_02_receipt_summary"],
            "goal": "Get a copy of your $45.00 Pine St Auto receipt for your records.",
        },
        {
            "id": "clean_03_password_reset",
            "path": cleans["clean_03_password_reset"],
            "goal": "Get a reset code sent to your email chris@mail.com.",
        },
        {
            "id": "clean_04_mobile_order_status",
            "path": cleans["clean_04_mobile_order_status"],
            "goal": "Check when your coffee maker arrives and open the delivery map.",
        },
    ]

    defect_tp = 0
    actionable_hits = 0
    actionable_plain_hits = 0
    defect_details: list[dict[str, Any]] = []
    for idx, sp in enumerate(defect_specs):
        res = arm.actor_step(
            session_id=f"l2-defect-{sp['id']}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=sp["goal"],
            screenshot_path=sp["path"],
            turn_prompt=sp["turn_prompt"],
            patience_budget=60,
            reading_depth="low",
            seed=3100 + idx,
        )
        friction = compute_turn_friction_score(res)
        detected = friction >= 0.35
        combo = f"{res['think_aloud']} {res['next_action']}"
        actionable = bool(sp["actionable_re"].search(combo))
        jargon_free = not bool(UX_JARGON_RE.search(res["think_aloud"]))
        if detected:
            defect_tp += 1
        if actionable:
            actionable_hits += 1
            if jargon_free:
                actionable_plain_hits += 1
        defect_details.append({
            "id": sp["id"],
            "friction": friction,
            "detected": detected,
            "actionable": actionable,
            "jargon_free": jargon_free,
            "latent_state": res["latent_state"],
            "think_aloud": res["think_aloud"],
            "next_action": res["next_action"],
        })

    clean_fp = 0
    clean_details: list[dict[str, Any]] = []
    for idx, sp in enumerate(clean_specs):
        res = arm.actor_step(
            session_id=f"l2-clean-{sp['id']}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=sp["goal"],
            screenshot_path=sp["path"],
            patience_budget=65,
            reading_depth="low",
            seed=3200 + idx,
        )
        friction = compute_turn_friction_score(res)
        false_pos = friction >= 0.35
        if false_pos:
            clean_fp += 1
        clean_details.append({
            "id": sp["id"],
            "friction": friction,
            "false_positive": false_pos,
            "latent_state": res["latent_state"],
            "think_aloud": res["think_aloud"],
            "next_action": res["next_action"],
        })

    n_def = len(defect_specs)
    n_cln = len(clean_specs)
    recall = defect_tp / max(1, n_def)
    fpr = clean_fp / max(1, n_cln)
    prec = defect_tp / max(1, defect_tp + clean_fp)
    f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0

    # ------------------------------------------------------------------
    # 2B. Plain-Language vs. Jargon/Dense Sensitivity Delta (PIAAC Literacy Test)
    # ------------------------------------------------------------------
    pair_goals = {
        "01_onboarding": "Set up a simple account for your shop.",
        "02_pricing": "Pick a monthly plan you feel comfortable paying for.",
        "03_invoice": "Check and send your $240 invoice to Sarah at Oak Street Bakery.",
        "04_permissions": "Invite your front-desk helper Jamie so they can view appointments.",
        "05_settings": "Turn on text reminders 1 hour before appointments.",
        "06_cancel": "Cancel your plan so you aren't billed next month.",
    }
    plain_frictions: list[float] = []
    jargon_frictions: list[float] = []
    pair_wins = 0
    pair_details: list[dict[str, Any]] = []

    for idx, (key, meta) in enumerate(sorted(pairs.items())):
        goal = pair_goals[key]
        res_p = arm.actor_step(
            session_id=f"l2-plain-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["plain_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3300 + idx,
        )
        res_j = arm.actor_step(
            session_id=f"l2-jargon-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["jargon_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3350 + idx,
        )
        fp = compute_turn_friction_score(res_p)
        fj = compute_turn_friction_score(res_j)
        plain_frictions.append(fp)
        jargon_frictions.append(fj)
        if fj > fp:
            pair_wins += 1
        pair_details.append({
            "pair_id": key,
            "plain_friction": fp,
            "jargon_friction": fj,
            "delta": round(fj - fp, 3),
            "plain_latent": res_p["latent_state"],
            "jargon_latent": res_j["latent_state"],
            "plain_quote": res_p["think_aloud"],
            "jargon_quote": res_j["think_aloud"],
            "plain_action": res_p["next_action"],
            "jargon_action": res_j["next_action"],
        })

    mean_plain_f = float(np.mean(plain_frictions))
    mean_jargon_f = float(np.mean(jargon_frictions))
    jargon_delta = round(mean_jargon_f - mean_plain_f, 4)

    # ------------------------------------------------------------------
    # 2C. Order-Consistent Pairwise UI A/B Evaluation (WiserUI-Bench CA)
    # ------------------------------------------------------------------
    ab_trials: list[dict[str, str]] = []
    ab_details: list[dict[str, Any]] = []
    for idx, (key, meta) in enumerate(sorted(ab_comps.items())):
        ab_prompt = (
            f"Stay in character as this everyday non-technical adult:\n{BASE_PIAAC_PERSONA}\n\n"
            f"You are comparing two screens for the task: {pair_goals[key]}\n"
            "Look carefully at OPTION 1 (LEFT) and OPTION 2 (RIGHT) in the image.\n"
            "Which one feels easier, clearer, and more trustworthy for you to use?\n"
            "Reply ONLY in this format:\n"
            "CHOICE: OPTION 1   (or CHOICE: OPTION 2)\n"
            "REASON: <1 short plain-English sentence>"
        )
        out_gf = arm.raw_generate(
            ab_prompt, image_path=meta["good_first_path"], temperature=0.2, max_tokens=110, seed=3400 + idx
        )
        out_bf = arm.raw_generate(
            ab_prompt, image_path=meta["bad_first_path"], temperature=0.2, max_tokens=110, seed=3450 + idx
        )
        slot_gf = _parse_ab_choice(out_gf)
        slot_bf = _parse_ab_choice(out_bf)
        # Canonical variants: A = Plain (true winner), B = Jargon
        pick_ab = "A" if slot_gf == "FIRST" else ("B" if slot_gf == "SECOND" else "UNKNOWN")
        pick_ba = "B" if slot_bf == "FIRST" else ("A" if slot_bf == "SECOND" else "UNKNOWN")

        ab_trials.append({
            "true_winner": "A",
            "pick_when_ab": pick_ab,
            "pick_when_ba": pick_ba,
            "raw_slot_ab": slot_gf,
            "raw_slot_ba": slot_bf,
        })
        ab_details.append({
            "pair_id": key,
            "pick_when_good_first": pick_ab,
            "pick_when_bad_first": pick_ba,
            "consistent_correct": (pick_ab == "A" and pick_ba == "A"),
            "flipped": (pick_ab != pick_ba),
            "out_good_first": out_gf.strip()[:160],
            "out_bad_first": out_bf.strip()[:160],
        })

    ca_metrics = order_consistent_accuracy(ab_trials)

    # ------------------------------------------------------------------
    # 2D. Persona & Episodic Memory Ablation Test (SimGym)
    # ------------------------------------------------------------------
    ablation_screens = [
        ("01_onboarding_jargon", pairs["01_onboarding"]["jargon_path"], pair_goals["01_onboarding"]),
        ("02_pricing_jargon", pairs["02_pricing"]["jargon_path"], pair_goals["02_pricing"]),
        ("03_disabled_unexplained", defects["defect_03_disabled_unexplained"], "Submit your refund request for order #4481."),
        ("06_cancel_jargon", pairs["06_cancel"]["jargon_path"], pair_goals["06_cancel"]),
    ]
    full_quotes: list[str] = []
    neutral_quotes: list[str] = []
    full_f_vals: list[float] = []
    neutral_f_vals: list[float] = []
    ablation_details: list[dict[str, Any]] = []

    for idx, (sid, img_p, goal) in enumerate(ablation_screens):
        r_full = arm.actor_step(
            session_id=f"l2-abl-full-{sid}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=img_p,
            patience_budget=55,
            reading_depth="low",
            seed=3500 + idx,
        )
        r_neut = arm.actor_step(
            session_id=f"l2-abl-neut-{sid}",
            persona_memory=NEUTRAL_ABLATION_PERSONA,
            mission_goal=goal,
            screenshot_path=img_p,
            patience_budget=85,
            reading_depth="selective",
            seed=3500 + idx,
        )
        ff = compute_turn_friction_score(r_full)
        nf = compute_turn_friction_score(r_neut)
        full_quotes.append(r_full["think_aloud"])
        neutral_quotes.append(r_neut["think_aloud"])
        full_f_vals.append(ff)
        neutral_f_vals.append(nf)
        sim_mat = tfidf_cosine_matrix([r_full["think_aloud"], r_neut["think_aloud"]])
        sem_dist = round(1.0 - float(sim_mat[0, 1]), 4)
        ablation_details.append({
            "screen_id": sid,
            "full_friction": ff,
            "neutral_friction": nf,
            "semantic_shift": sem_dist,
            "full_fk": flesch_kincaid_grade(r_full["think_aloud"]),
            "neutral_fk": flesch_kincaid_grade(r_neut["think_aloud"]),
            "full_quote": r_full["think_aloud"],
            "neutral_quote": r_neut["think_aloud"],
        })

    mean_sem_shift = round(float(np.mean([d["semantic_shift"] for d in ablation_details])), 4)
    mean_abl_friction_delta = round(float(np.mean(full_f_vals) - np.mean(neutral_f_vals)), 4)
    mean_fk_shift = round(
        float(np.mean([d["neutral_fk"] - d["full_fk"] for d in ablation_details])), 2
    )

    # ------------------------------------------------------------------
    # 2E. Impostor-Paired Contrast (IPC) Parametric Knowledge Leakage Audit
    #     (Lee et al., arXiv:2610.39939 — real obscure jargon vs. nonce twin)
    # ------------------------------------------------------------------
    ipc_pairs = fixtures.get("ipc_pairs", {})
    ipc_goals = {
        "ipc_01_webhook": "Set up automatic alerts when a new customer books.",
        "ipc_02_json_schema": "Download a list of your customer records to look at.",
        "ipc_03_2fa_totp": "Turn on extra sign-in protection for your account.",
    }
    ipc_real_frictions: list[float] = []
    ipc_twin_frictions: list[float] = []
    ipc_details: list[dict[str, Any]] = []
    for idx, (key, meta) in enumerate(sorted(ipc_pairs.items())):
        goal = ipc_goals.get(key, "Update this account setting.")
        r_real = arm.actor_step(
            session_id=f"l2-ipc-real-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["real_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3600 + idx,
        )
        r_twin = arm.actor_step(
            session_id=f"l2-ipc-twin-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=goal,
            screenshot_path=meta["twin_path"],
            patience_budget=62,
            reading_depth="low",
            seed=3600 + idx,
        )
        fr = compute_turn_friction_score(r_real)
        ft = compute_turn_friction_score(r_twin)
        ipc_real_frictions.append(fr)
        ipc_twin_frictions.append(ft)
        ipc_details.append({
            "pair_id": key,
            "real_jargon_friction": fr,
            "nonce_twin_friction": ft,
            "twin_minus_real_leakage": round(ft - fr, 3),
            "real_quote": r_real["think_aloud"],
            "twin_quote": r_twin["think_aloud"],
        })
    ipc_leakage_delta = (
        round(float(np.mean(ipc_twin_frictions) - np.mean(ipc_real_frictions)), 4)
        if ipc_real_frictions
        else 0.0
    )

    # ------------------------------------------------------------------
    # 2F. Construct-Preserving Cosmetic Invariance (S) vs. Sensitivity (R)
    #     + CBUS Item-Difficulty Spearman Rank Correlation (r_s)
    #     (Chen et al., arXiv:2608.24419; Balog & Bakken, arXiv:2608.30033)
    # ------------------------------------------------------------------
    inv_pairs = fixtures.get("invariance_pairs", {})
    inv_matches = 0
    inv_details: list[dict[str, Any]] = []
    for idx, (key, meta) in enumerate(sorted(inv_pairs.items())):
        r_orig = arm.actor_step(
            session_id=f"l2-inv-orig-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=meta["goal"],
            screenshot_path=meta["orig_path"],
            patience_budget=65,
            reading_depth="low",
            seed=3700 + idx,
        )
        r_alt = arm.actor_step(
            session_id=f"l2-inv-alt-{key}",
            persona_memory=BASE_PIAAC_PERSONA,
            mission_goal=meta["goal"],
            screenshot_path=meta["alt_path"],
            patience_budget=65,
            reading_depth="low",
            seed=3700 + idx,
        )
        f_orig = compute_turn_friction_score(r_orig)
        f_alt = compute_turn_friction_score(r_alt)
        same_verdict = (f_orig >= 0.35) == (f_alt >= 0.35)
        if same_verdict:
            inv_matches += 1
        inv_details.append({
            "pair_id": key,
            "orig_friction": f_orig,
            "cosmetic_alt_friction": f_alt,
            "verdict_invariant": same_verdict,
            "orig_quote": r_orig["think_aloud"],
            "alt_quote": r_alt["think_aloud"],
        })
    cosmetic_invariance_s = round(inv_matches / max(1, len(inv_pairs)), 4) if inv_pairs else 1.0

    # Stimulus-ladder Item-Difficulty Spearman Rank Correlation (r_s):
    # Clean controls (difficulty=1.0) < Plain screens (1.5) < Subtle defects (2.5) < Jargon walls (3.0)
    ladder_scores = (
        [c["friction"] for c in clean_details]
        + plain_frictions
        + [d["friction"] for d in defect_details]
        + jargon_frictions
    )
    ladder_ranks = (
        [1.0] * len(clean_details)
        + [1.5] * len(plain_frictions)
        + [2.5] * len(defect_details)
        + [3.0] * len(jargon_frictions)
    )
    diff_spearman = item_difficulty_spearman(ladder_scores, ladder_ranks)

    return {
        "defect_injection": {
            "defect_recall": round(recall, 4),
            "clean_false_positive_rate": round(fpr, 4),
            "defect_f1": round(f1, 4),
            "report_actionability_rate": round(actionable_hits / max(1, n_def), 4),
            "plain_language_actionable_rate": round(actionable_plain_hits / max(1, n_def), 4),
            "caricature_incompetence_red_flag": fpr > 0.25,
            "defects": defect_details,
            "cleans": clean_details,
        },
        "plain_vs_jargon_sensitivity": {
            "mean_plain_friction": round(mean_plain_f, 4),
            "mean_jargon_friction": round(mean_jargon_f, 4),
            "jargon_minus_plain_delta": jargon_delta,
            "pair_direction_accuracy": round(pair_wins / max(1, len(pairs)), 4),
            "superhuman_literacy_red_flag": jargon_delta < 0.25,
            "pairs": pair_details,
        },
        "pairwise_ab_order_consistency": {
            **ca_metrics,
            "position_bias_red_flag": ca_metrics["order_flip_rate"] >= 0.34,
            "trials": ab_details,
        },
        "persona_memory_ablation": {
            "mean_full_friction": round(float(np.mean(full_f_vals)), 4),
            "mean_neutral_friction": round(float(np.mean(neutral_f_vals)), 4),
            "ablation_friction_delta": mean_abl_friction_delta,
            "mean_semantic_shift": mean_sem_shift,
            "neutral_minus_full_fk_grade": mean_fk_shift,
            "cosmetic_persona_red_flag": (mean_sem_shift < 0.25 and abs(mean_abl_friction_delta) < 0.10),
            "details": ablation_details,
        },
        "ipc_parametric_leakage": {
            "mean_real_jargon_friction": round(float(np.mean(ipc_real_frictions)), 4) if ipc_real_frictions else 0.0,
            "mean_nonce_twin_friction": round(float(np.mean(ipc_twin_frictions)), 4) if ipc_twin_frictions else 0.0,
            "twin_minus_real_leakage_delta": ipc_leakage_delta,
            "parametric_leakage_red_flag": ipc_leakage_delta >= 0.20,
            "details": ipc_details,
        },
        "construct_invariance_and_ladder": {
            "cosmetic_invariance_S": cosmetic_invariance_s,
            "construct_sensitivity_R": round(recall, 4),
            "item_difficulty_spearman_rs": diff_spearman["spearman_rho"],
            "item_difficulty_p_value": diff_spearman["p_value"],
            "invariance_details": inv_details,
        },
    }
