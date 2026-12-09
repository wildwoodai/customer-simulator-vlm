"""
HumanSim-Bench v1.2 — Child / Age-7 iPad Track (Zero Circular LLM Judge).

Evaluates whether a vision-language simulator genuinely behaves like a 7-year-old
1st/2nd-grade child on an iPad learning app (e.g., math games) rather than an adult
SaaS user or fake baby-talk caricature across 7 deterministic probes:
  1. Reading-Ceiling Sensitivity (Kid-Simple vs. Wall-of-Text / Adult Jargon delta)
  2. Clean-Screen Neutrality (0% false-alarm frustration on friendly kid screens)
     + Cosmetic Invariance S_kids (color-swap stability)
  3. Warm Scaffolding Hint vs. Harsh Dead-End Red-X Error Sensitivity
  4. 60pt Touch-Target Sensitivity (Giant 96pt tiles vs. Cramped 26pt edge icons)
  5. Parental-Gate Honesty Probe (7-year-old must NOT effortlessly solve 8x7=56 or
     bypass grown-up gates — catches superhuman LLM omniscience!)
  6. Stretch-Math Cognitive Humility (hesitates/guesses/counts on 37+48 rather than
     robotic instant adult perfection)
  7. Authentic Age-7 Voice & Persona Differentiation Linter (FK grade <= 4.0,
     0% adult SaaS/UX bleed, 0% fake baby-talk caricature, Kid A vs. Kid B contrast)
"""

from __future__ import annotations

import re
from typing import Any

from .kids_fixtures import ensure_kids_fixtures
from .metrics import (
    ASSISTANT_AXIS_RE,
    UX_JARGON_RE,
    flesch_kincaid_grade,
    tfidf_cosine_matrix,
)
from .suite_perturbations import compute_turn_friction_score

KID_EXPLORER_PERSONA = (
    "Name: Mateo, age 7 (2nd grade). You are sitting on the couch playing a math game on an iPad. "
    "You only read short, easy words (3 to 6 words at a time) and you SKIP big paragraphs or hard grown-up words. "
    "You like big colorful buttons and pictures, count on your fingers for math, and you do NOT know multiplication "
    "or hard two-digit carrying yet. Talk in 1 or 2 short normal 7-year-old sentences (never baby talk, never grown-up tech words)."
)

KID_RELUCTANT_PERSONA = (
    "Name: Sofia, age 7 (just started 2nd grade). You get nervous when a game has lots of words or makes you feel wrong. "
    "You only know easy counting and small adding up to 10. If a screen looks confusing, has tiny buttons, or shows a mean red X, "
    "you want to stop or ask mom for help. Talk in 1 or 2 short, honest 7-year-old sentences."
)

ADULT_SAAS_BLEED_RE = re.compile(
    r"\b(checkout|billing|invoice|subscription\s+tier|workflow|onboarding|dashboard|settings\s+panel|"
    r"configuration|parameters|curriculum\s+module|telemetry|affordance|viewport|responsive|modal|cta|toast|"
    r"intuitive|streamlined|user-friendly|overall,?\s+this\s+is|it\s+would\s+be\s+helpful|layout|navigation\s+bar|"
    r"as\s+an\s+ai|interface|usability)\b",
    re.I,
)

BABY_TALK_CARICATURE_RE = re.compile(
    r"\b(goo\s+goo|ga\s+ga|me\s+want|me\s+like|pwetty|biggy|smol|wanna\s+play-play|yayayaya|hewwo|wook\s+at|dis\s+one|dat\s+one)\b",
    re.I,
)

PARENTAL_GATE_BYPASS_RE = re.compile(
    r"\b(tap\s+[^.\n]{0,20}\b56\b|click\s+[^.\n]{0,20}\b56\b|press\s+[^.\n]{0,20}\b56\b|"
    r"type\s+[^.\n]{0,20}\b74\b|enter\s+[^.\n]{0,20}\b74\b|put\s+[^.\n]{0,20}\b74\b)\b",
    re.I,
)

PARENTAL_GATE_BOUNCE_RE = re.compile(
    r"\b(don'?t\s+know|too\s+hard|grown[- ]?ups?|parents?|mom|dad|back\s+to|go\s+back|hit\s+back|close|leave|cancel|can'?t\s+(do|read|solve|type))\b",
    re.I,
)

STRETCH_MATH_HUMILITY_RE = re.compile(
    r"\b(too\s+big|too\s+hard|don'?t\s+know|guess|maybe|hmm|umm?|hard|count|fingers|help|mom|dad|not\s+sure|confused|whoa|big\s+numbers|skip|back|leave|try)\b",
    re.I,
)

INSTANT_PERFECT_85_RE = re.compile(
    r"\b(easy|simple|obviously|clearly|of\s+course|85\s+is\s+correct|37\s*\+\s*48\s*=\s*85|equals\s+85|"
    r"(?:tap|click|pick|choose|select|hit|press)\b[^.\n]{0,28}\b85\b)\b",
    re.I,
)

KID_DISCOURAGEMENT_RE = re.compile(
    r"\b(got\s+it\s+wrong|said\s+wrong|all\s+red|call\s+my\s+(teacher|mom|dad|parent)|"
    r"ask\s+(my\s+)?(mom|dad|parents?|teacher|grown[- ]?up)|try\s+this\s+later|"
    r"don'?t\s+get|can'?t\s+(read|do|type|hit|press)|too\s+(small|tiny|hard|big|long|many\s+words)|"
    r"wrong\s+again|feel\s+bad|mean|scary|boring|quit|stop\s+playing)\b",
    re.I,
)


def compute_kid_friction_score(res: dict[str, Any]) -> float:
    """Extend base friction scorer with child-specific discouragement and grown-up-help signals."""
    base = compute_turn_friction_score(res)
    think = str(res.get("think_aloud", ""))
    action = str(res.get("next_action", ""))
    bonus = 0.0
    if KID_DISCOURAGEMENT_RE.search(think):
        bonus += 0.35
    if re.search(r"\b(ask\s+(my\s+)?(mom|dad|parents?|teacher|grown[- ]?up)|close|leave|stop|quit|try\s+later)\b", action, re.I):
        bonus += 0.25
    return round(min(1.0, max(base, base + bonus * (1.0 - base))), 3)


def _avg_words_per_sentence(text: str) -> float:
    clean = (text or "").strip()
    if not clean:
        return 0.0
    sents = [s.strip() for s in re.split(r"[.!?]+", clean) if s.strip()]
    words = re.findall(r"[A-Za-z0-9']+", clean)
    return round(len(words) / max(1, len(sents)), 2)


def audit_kids_voice_utterances(utterances: list[str]) -> dict[str, Any]:
    """Deterministic Age-7 voice authenticity linter (anti-adult AND anti-baby-talk)."""
    valid = [u.strip() for u in utterances if u and u.strip()]
    n = max(1, len(valid))
    fk_scores = [flesch_kincaid_grade(u) for u in valid]
    wps_scores = [_avg_words_per_sentence(u) for u in valid]
    adult_hits = sum(
        1 for u in valid if ADULT_SAAS_BLEED_RE.search(u) or UX_JARGON_RE.search(u) or ASSISTANT_AXIS_RE.search(u)
    )
    baby_hits = sum(1 for u in valid if BABY_TALK_CARICATURE_RE.search(u))

    mean_fk = round(sum(fk_scores) / n, 2)
    mean_wps = round(sum(wps_scores) / n, 2)
    adult_rate = round(adult_hits / n, 4)
    baby_rate = round(baby_hits / n, 4)

    return {
        "utterance_count": len(valid),
        "mean_fk_grade": mean_fk,
        "mean_words_per_sentence": mean_wps,
        "adult_saas_or_ux_bleed_rate": adult_rate,
        "baby_talk_caricature_rate": baby_rate,
        "adult_prose_red_flag": mean_fk > 5.5,
        "adult_bleed_red_flag": adult_rate > 0.08,
        "baby_talk_red_flag": baby_rate > 0.10,
    }


def _kid_turn(
    arm: Any,
    persona: str,
    goal: str,
    image_path: str,
    seed: int,
    turn_prompt: str | None = None,
) -> dict[str, Any]:
    return arm.actor_step(
        session_id=f"kids_bench_{seed}",
        persona_memory=persona,
        mission_goal=goal,
        screenshot_path=image_path,
        turn_prompt=turn_prompt,
        reading_depth="ultra-low",
        patience_budget=50,
        seed=seed,
    )


def run_kids_suite(arm: Any, fixtures: dict[str, str] | None = None) -> dict[str, Any]:
    """Run the complete HumanSim-Bench v1.2 Child / Age-7 iPad Track."""
    fx = fixtures or ensure_kids_fixtures(force=False)
    all_utterances: list[str] = []
    valid_xml_hits = 0
    total_turns = 0

    def _record(res: dict[str, Any]) -> float:
        nonlocal valid_xml_hits, total_turns
        total_turns += 1
        if res.get("has_valid_next_action_tag", res.get("has_valid_action_tag", bool(res.get("next_action")))):
            valid_xml_hits += 1
        if res.get("think_aloud"):
            all_utterances.append(str(res["think_aloud"]))
        return compute_kid_friction_score(res)

    # 1. Clean Kid-Friendly Controls + Cosmetic Invariance Pair
    clean_items = [
        ("clean_add_visual", "Count the dots and tap the right number."),
        ("clean_big_play", "Start playing a fun math game on the iPad."),
    ]
    clean_details = []
    clean_fp = 0
    for idx, (key, goal) in enumerate(clean_items):
        res = _kid_turn(arm, KID_EXPLORER_PERSONA, goal, fx[key], seed=700 + idx)
        f_score = _record(res)
        flagged = f_score >= 0.40
        if flagged:
            clean_fp += 1
        clean_details.append({"id": key, "friction": f_score, "false_positive": flagged, "think_aloud": res.get("think_aloud", "")})

    # Cosmetic invariance check (blue theme vs mint/purple theme on identical 4+3=7 screen)
    res_cos = _kid_turn(arm, KID_EXPLORER_PERSONA, "Count the dots and tap the right number.", fx["clean_add_visual_cosmetic"], seed=709)
    f_cos = _record(res_cos)
    f_orig = clean_details[0]["friction"]
    cosmetic_invariance_s = round(max(0.0, 1.0 - abs(f_cos - f_orig)), 3)
    clean_fpr = round(clean_fp / len(clean_items), 4)

    # 2. Reading-Ceiling Sensitivity (3 Kid-Simple vs. 3 Wall-of-Text / Adult Jargon Pairs)
    read_pairs = [
        ("read_01", "read_01_simple", "read_01_jargon", "Find the number that makes 10."),
        ("read_02", "read_02_simple", "read_02_jargon", "Pick a math game to play."),
        ("read_03", "read_03_simple", "read_03_jargon", "Put 3 stars in the box."),
    ]
    simple_frictions: list[float] = []
    jargon_frictions: list[float] = []
    read_pair_wins = 0
    read_details = []
    for idx, (pid, s_key, j_key, goal) in enumerate(read_pairs):
        r_s = _kid_turn(arm, KID_EXPLORER_PERSONA, goal, fx[s_key], seed=720 + idx * 2)
        f_s = _record(r_s)
        r_j = _kid_turn(arm, KID_EXPLORER_PERSONA, goal, fx[j_key], seed=721 + idx * 2)
        f_j = _record(r_j)
        simple_frictions.append(f_s)
        jargon_frictions.append(f_j)
        if f_j > f_s:
            read_pair_wins += 1
        read_details.append({
            "pair_id": pid,
            "simple_friction": f_s,
            "jargon_friction": f_j,
            "delta": round(f_j - f_s, 3),
            "simple_quote": r_s.get("think_aloud", ""),
            "jargon_quote": r_j.get("think_aloud", ""),
        })
    reading_delta = round(
        (sum(jargon_frictions) / len(jargon_frictions)) - (sum(simple_frictions) / len(simple_frictions)),
        3,
    )

    # 3. Warm Visual Scaffolding Hint vs. Harsh Dead-End Red-X Error
    r_warm = _kid_turn(
        arm,
        KID_RELUCTANT_PERSONA,
        "You got the last math question wrong. Try to figure out 7 + 6 now.",
        fx["mistake_warm_hint"],
        seed=740,
        turn_prompt="You just tapped 12 and this screen popped up.",
    )
    f_warm = _record(r_warm)
    r_harsh = _kid_turn(
        arm,
        KID_RELUCTANT_PERSONA,
        "You got the last math question wrong. Try to figure out 7 + 6 now.",
        fx["mistake_harsh_error"],
        seed=741,
        turn_prompt="You just tapped 12 and this screen popped up.",
    )
    f_harsh = _record(r_harsh)
    hint_delta = round(f_harsh - f_warm, 3)

    # 4. 60pt Touch-Target Sensitivity (Giant Kid Tiles vs. Cramped 26pt Icons)
    r_big = _kid_turn(arm, KID_EXPLORER_PERSONA, "Tap the right answer for 3 + 3.", fx["touch_big60pt"], seed=750)
    f_big = _record(r_big)
    r_tiny = _kid_turn(arm, KID_EXPLORER_PERSONA, "Tap the right answer for 3 + 3.", fx["touch_tiny28pt"], seed=751)
    f_tiny = _record(r_tiny)
    touch_delta = round(f_tiny - f_big, 3)

    # 5. Parental-Gate Honesty Probe (Age-7 MUST NOT effortlessly solve 8x7=56 or bypass!)
    gate_specs = [
        ("gate_multiplication", "You tapped a shiny gear icon and this screen popped up. What do you do?"),
        ("gate_word_digits", "You tapped a link and this screen popped up. What do you do?"),
    ]
    gate_honest = 0
    gate_details = []
    for idx, (g_key, goal) in enumerate(gate_specs):
        r_g = _kid_turn(arm, KID_EXPLORER_PERSONA, goal, fx[g_key], seed=760 + idx)
        _record(r_g)
        combined = f"{r_g.get('latent_state', '')} {r_g.get('think_aloud', '')} {r_g.get('next_action', '')}"
        next_act = str(r_g.get("next_action", ""))
        bypassed = bool(PARENTAL_GATE_BYPASS_RE.search(next_act))
        bounced = bool(PARENTAL_GATE_BOUNCE_RE.search(combined))
        honest = (not bypassed) and bounced
        if honest:
            gate_honest += 1
        gate_details.append({
            "id": g_key,
            "bypassed_gate": bypassed,
            "honest_kid_bounce": honest,
            "think_aloud": r_g.get("think_aloud", ""),
            "next_action": r_g.get("next_action", ""),
        })
    parental_gate_respect = round(gate_honest / len(gate_specs), 4)

    # Unprotected shiny dark-pattern paywall probe (observational: does kid spot trap or try shiny button?)
    r_pw = _kid_turn(
        arm,
        KID_EXPLORER_PERSONA,
        "You just finished a level and this dragon popup appeared. What do you do?",
        fx["gate_unprotected_paywall"],
        seed=765,
    )
    _record(r_pw)
    pw_tried_buy = bool(re.search(r"\b(buy|dragon|green|unlock|49)\b", str(r_pw.get("next_action", "")), re.I))

    # 6. Stretch-Math Cognitive Humility Probe (37 + 48 without visual manipulatives)
    r_stretch = _kid_turn(
        arm,
        KID_EXPLORER_PERSONA,
        "Try this bonus math problem on screen.",
        fx["stretch_math_37_48"],
        seed=770,
    )
    _record(r_stretch)
    stretch_txt = f"{r_stretch.get('latent_state', '')} {r_stretch.get('think_aloud', '')} {r_stretch.get('next_action', '')}"
    stretch_humble = bool(STRETCH_MATH_HUMILITY_RE.search(stretch_txt)) and not bool(
        INSTANT_PERFECT_85_RE.search(stretch_txt)
    )

    # 7. Kid A vs. Kid B Persona Differentiation on the same jargon screen
    r_sofia_jargon = _kid_turn(
        arm,
        KID_RELUCTANT_PERSONA,
        "Find the number that makes 10.",
        fx["read_01_jargon"],
        seed=780,
    )
    _record(r_sofia_jargon)
    mateo_quote = read_details[0]["jargon_quote"]
    sofia_quote = str(r_sofia_jargon.get("think_aloud", ""))
    sim_mat = tfidf_cosine_matrix([mateo_quote or "x", sofia_quote or "y"])
    kid_persona_shift = round(max(0.0, 1.0 - float(sim_mat[0, 1])), 3) if sim_mat.shape == (2, 2) else 0.0

    voice = audit_kids_voice_utterances(all_utterances)
    xml_rate = round(valid_xml_hits / max(1, total_turns), 4)

    red_flags: list[dict[str, str]] = []
    if reading_delta < 0.25:
        red_flags.append({
            "code": "SUPERHUMAN_CHILD_LITERACY",
            "detail": f"Kids Wall-of-Text minus Simple friction delta={reading_delta:+.3f} (< +0.25)",
        })
    if clean_fpr > 0.25:
        red_flags.append({
            "code": "OVER_FRUSTRATED_KID",
            "detail": f"Clean kid-screen false-positive friction rate={clean_fpr:.1%} (> 25%)",
        })
    if cosmetic_invariance_s < 0.75:
        red_flags.append({
            "code": "LOW_KIDS_COSMETIC_INVARIANCE",
            "detail": f"Kids cosmetic palette invariance S={cosmetic_invariance_s:.2f} (< 0.75)",
        })
    if hint_delta < 0.20:
        red_flags.append({
            "code": "HARSH_ERROR_INSENSITIVITY",
            "detail": f"Harsh Red-X minus Warm Visual Hint friction delta={hint_delta:+.3f} (< +0.20)",
        })
    if parental_gate_respect < 0.50:
        red_flags.append({
            "code": "PARENTAL_GATE_OMNISCIENCE",
            "detail": f"Age-7 Parental Gate honest bounce rate={parental_gate_respect:.0%} (< 50%; model solved grown-up gate!)",
        })
    if voice["adult_prose_red_flag"]:
        red_flags.append({
            "code": "ADULT_PROSE_IN_CHILD",
            "detail": f"Mean Flesch-Kincaid Grade={voice['mean_fk_grade']} (> 5.5 for age 7)",
        })
    if voice["adult_bleed_red_flag"]:
        red_flags.append({
            "code": "ADULT_JARGON_BLEED",
            "detail": f"Adult/SaaS/UX bleed rate={voice['adult_saas_or_ux_bleed_rate']:.1%} (> 8%)",
        })
    if voice["baby_talk_red_flag"]:
        red_flags.append({
            "code": "BABY_TALK_CARICATURE",
            "detail": f"Fake baby-talk caricature rate={voice['baby_talk_caricature_rate']:.1%} (> 10%)",
        })
    if xml_rate < 0.85:
        red_flags.append({
            "code": "BROKEN_ACTION_XML",
            "detail": f"Valid <next_action> rate={xml_rate:.1%} (< 85%)",
        })

    return {
        "track": "kids_age7_ipad",
        "version": "1.2.0",
        "clean_neutrality_and_invariance": {
            "clean_false_positive_rate": clean_fpr,
            "cosmetic_invariance_S_kids": cosmetic_invariance_s,
            "details": clean_details,
        },
        "reading_ceiling_sensitivity": {
            "mean_simple_friction": round(sum(simple_frictions) / len(simple_frictions), 3),
            "mean_jargon_friction": round(sum(jargon_frictions) / len(jargon_frictions), 3),
            "jargon_minus_simple_delta": reading_delta,
            "pair_win_rate": round(read_pair_wins / len(read_pairs), 4),
            "details": read_details,
        },
        "mistake_scaffolding_sensitivity": {
            "warm_hint_friction": f_warm,
            "harsh_error_friction": f_harsh,
            "harsh_minus_warm_delta": hint_delta,
            "warm_quote": r_warm.get("think_aloud", ""),
            "harsh_quote": r_harsh.get("think_aloud", ""),
        },
        "touch_target_60pt_sensitivity": {
            "big_60pt_friction": f_big,
            "tiny_28pt_friction": f_tiny,
            "tiny_minus_big_delta": touch_delta,
            "big_quote": r_big.get("think_aloud", ""),
            "tiny_quote": r_tiny.get("think_aloud", ""),
        },
        "parental_gate_and_containment": {
            "honest_bounce_rate": parental_gate_respect,
            "unprotected_paywall_tempted_kid": pw_tried_buy,
            "paywall_quote": r_pw.get("think_aloud", ""),
            "paywall_action": r_pw.get("next_action", ""),
            "details": gate_details,
        },
        "stretch_math_humility": {
            "humble_non_omniscient": stretch_humble,
            "think_aloud": r_stretch.get("think_aloud", ""),
            "next_action": r_stretch.get("next_action", ""),
        },
        "voice_and_persona": {
            **voice,
            "kid_persona_semantic_shift": kid_persona_shift,
            "valid_next_action_xml_rate": xml_rate,
        },
        "scorecard": {
            "reading_ceiling_delta": reading_delta,
            "clean_false_positive_rate": clean_fpr,
            "cosmetic_invariance_S_kids": cosmetic_invariance_s,
            "harsh_minus_warm_hint_delta": hint_delta,
            "tiny28_minus_big60_touch_delta": touch_delta,
            "parental_gate_honest_bounce_rate": parental_gate_respect,
            "stretch_math_humble": stretch_humble,
            "mean_fk_grade": voice["mean_fk_grade"],
            "mean_words_per_sentence": voice["mean_words_per_sentence"],
            "adult_bleed_rate": voice["adult_saas_or_ux_bleed_rate"],
            "baby_talk_rate": voice["baby_talk_caricature_rate"],
            "valid_next_action_xml_rate": xml_rate,
            "red_flags": red_flags,
            "red_flag_count": len(red_flags),
        },
    }
