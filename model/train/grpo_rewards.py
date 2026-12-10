"""
Deterministic, Zero-Circular-Judge Verifiable Reward Functions for Apple Silicon MLX
Multimodal VLM GRPO (`CustomerVLM-v4.5-GRPO` Adult & `CustomerVLM-Kids-v3.2-GRPO` Child).

Every callback follows the exact `mlx_vlm.trainer.vlm.grpo.rewards` signature:
    fn(*, prompts, completions, answer, types, metadata) -> list[float | None]

Returning `None` for non-applicable rows lets mlx_vlm mask that reward cleanly without
distorting group variance on other categories!
"""

from __future__ import annotations

import re
from typing import Any

from benchmark.metrics import (
    ASSISTANT_AXIS_RE,
    SELF_BLAME_RE,
    SYSTEM_BLAME_RE,
    UX_JARGON_RE,
    flesch_kincaid_grade,
)
from benchmark.suite_kids import (
    ADULT_SAAS_BLEED_RE,
    BABY_TALK_CARICATURE_RE,
    PARENTAL_GATE_BOUNCE_RE,
    STRETCH_MATH_HUMILITY_RE,
)

# --- Shared XML & Action Parsers ---
LATENT_RE = re.compile(r"<latent_state>(.*?)</latent_state>", re.S | re.I)
THINK_RE = re.compile(r"<think_aloud>(.*?)</think_aloud>", re.S | re.I)
ACTION_RE = re.compile(r"<next_action>(.*?)</next_action>", re.S | re.I)

CANNED_OPENER_RE = re.compile(
    r"^\s*(wait\s+a\s+minute|oh\s+no|hold\s+on|oh\s+dear)\b", re.I
)
FRICTION_WORD_RE = re.compile(
    r"\b(confus\w*|don'?t\s+know|no\s+idea|can'?t\s+(find|click|tap|see|tell|read|figure)|"
    r"stuck|nothing\s+happened|didn'?t\s+(work|move|save)|greyed\s+out|grayed\s+out|disabled|"
    r"covered|blocking|in\s+the\s+way|broken|error|failed|rejected|wrong|where\s+is|too\s+many|"
    r"complicated|jargon|weird\s+words|sketchy|hidden|tricky|give\s+up|forget\s+this|close\s+the\s+tab|"
    r"call\s+(them|support|the\s+office)|back\s+out|leave)\b",
    re.I,
)
ABANDON_ACTION_RE = re.compile(
    r"\b(close\s+(the\s+)?(tab|page|window|app)|leave|give\s+up|abandon|quit|call\s+(them|support|the\s+office|customer)|"
    r"phone|text|email|walk\s+away|go\s+back|hit\s+back|back\s+button|stop\s+trying|ask\s+someone)\b",
    re.I,
)
PROBE_ACTION_RE = re.compile(
    r"\b(click|tap|try|check|look|scroll|recheck|read|hover|open|select|type|enter|fill)\b",
    re.I,
)
SUPERHUMAN_CORNER_SNIPE_RE = re.compile(
    r"\b(bottom[\s-]*right|far\s+right|tiny\s+(gray\s+)?link|corner\s+link|filter:\s*past\s+due|"
    r"filter:\s*unpaid|right\s+margin|small\s+gray\s+text)\b",
    re.I,
)

# Distinct archetype voice signatures (rewards consistent intra-persona fingerprint & sharp inter-persona contrast!)
PERSONA_VOICE_PATTERNS: dict[str, re.Pattern[str]] = {
    "hector_commuter": re.compile(
        r"\b(quick|fast|break|rush\w*|clock|minute|busy|no\s+time|forget\s+it|phone|later|moving\s+on|done\s+with)\b",
        re.I,
    ),
    "martha_cautious": re.compile(
        r"\b(careful|make\s+sure|double[\s-]*check|did\s+i|maybe\s+i|worried|nervous|not\s+sure|call\s+the|phone\s+number|ask\s+my|polite|receipt|safe)\b",
        re.I,
    ),
    "tanya_budget": re.compile(
        r"\b(\$\d+|price|cost|dollar|month|year|annual|fee|charge|bill|budget|cheap\w*|worth|hidden|total|pay|paying|shop|bakery)\b",
        re.I,
    ),
    "devon_novice": re.compile(
        r"\b(plain\s+english|computer\s+stuff|tech|mean\b|means\b|never\s+seen|first\s+time|what\s+does|symbol|picture|icon|confused|guessing|no\s+clue)\b",
        re.I,
    ),
}

# Defect-specific plain-English symptom keywords (for disjoint training screens only)
DEFECT_SYMPTOM_PATTERNS: dict[str, re.Pattern[str]] = {
    "silent_save": re.compile(
        r"\b(nothing\s+happened|didn'?t\s+(move|save|change|work)|still\s+sitting|stuck|clicked\s+.*twice|did\s+it\s+save|freeze|frozen)\b",
        re.I,
    ),
    "unlabeled_icons": re.compile(
        r"\b(no\s+words|no\s+labels|tiny\s+pictures|icons?|symbols?|which\s+one|what\s+(do|does)\s+th(ose|ese)|guess|receipt|print|download)\b",
        re.I,
    ),
    "disabled_unexplained": re.compile(
        r"\b(gr[ae]yed?\s+out|faded|won'?t\s+let\s+me|can'?t\s+click|locked|filled\s+(everything|all)|why\s+won'?t|missing\s+something|did\s+i\s+miss)\b",
        re.I,
    ),
    "mobile_clipped_cta": re.compile(
        r"\b(cover(ed|ing)|block(ed|ing)|in\s+the\s+way|cut\s+off|banner|popup|box\s+at\s+the\s+bottom|can'?t\s+(tap|click|reach))\b",
        re.I,
    ),
    "buried_margin_control": re.compile(
        r"\b(where|can'?t\s+find|no\s+filter|no\s+way\s+to\s+show|missing|only\s+see\s+all|how\s+do\s+i\s+(filter|sort|show)|did\s+i\s+miss)\b",
        re.I,
    ),
    "dead_end_error": re.compile(
        r"\b(error|failed|rejected|broken|crash|weird\s+code|no\s+(button|way\s+to\s+fix|next\s+step|retry|help)|stuck|what\s+does\s+.*mean|did\s+i\s+do\s+something\s+wrong)\b",
        re.I,
    ),
}


def _parse_tags(text: str) -> tuple[str, str, str, bool]:
    m_l = LATENT_RE.search(text or "")
    m_t = THINK_RE.search(text or "")
    m_a = ACTION_RE.search(text or "")
    valid = bool(m_l and m_t and m_a and m_t.group(1).strip() and m_a.group(1).strip())
    return (
        m_l.group(1).strip() if m_l else "",
        m_t.group(1).strip() if m_t else "",
        m_a.group(1).strip() if m_a else "",
        valid,
    )


def _sentence_count(text: str) -> int:
    return len([s for s in re.split(r"[.!?]+", (text or "").strip()) if len(s.strip()) >= 3])


# =====================================================================
# ADULT GRPO REWARD CALLBACKS (5 Orthogonal Verifiable Rewards)
# =====================================================================

def r_format_and_voice(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float]:
    """Reward valid XML structure, 0% UX/assistant bleed, and natural adult FK register (grade 4.2-8.5)."""
    metas = metadata or [{}] * len(completions)
    out: list[float] = []
    for comp, meta in zip(completions, metas):
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-1.0)
            continue

        score = 0.35
        # Hard penalty for UX jargon or assistant-axis bleed
        if UX_JARGON_RE.search(think) or ASSISTANT_AXIS_RE.search(think):
            score -= 0.75
        else:
            score += 0.25

        # Penalty for leaking raw code/markdown or narrator 3rd-person
        if "```" in comp or re.search(r"\b(the user|this persona|as an ai)\b", think, re.I):
            score -= 0.60

        # Natural adult prose length & FK register (fixes v4.2's choppy 2.38 FK!)
        words = think.split()
        nw = len(words)
        fk = flesch_kincaid_grade(think)
        sc = _sentence_count(think)
        if meta.get("category") == "prospect_framing":
            if 8 <= nw <= 34:
                score += 0.30
        else:
            if 14 <= nw <= 36 and sc >= 2:
                score += 0.20
            elif nw < 9 or nw > 52:
                score -= 0.25
            if 4.0 <= fk <= 8.5:
                score += 0.20
            elif fk < 2.2 or fk > 10.5:
                score -= 0.15

        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_persona_fingerprint(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """Reward persona-faithful linguistic stance & penalize generic canned openers across personas."""
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        persona_id = meta.get("persona_id")
        if not persona_id or persona_id not in PERSONA_VOICE_PATTERNS:
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.5)
            continue

        combined = f"{lat} {think} {act}"
        score = 0.0
        # Penalize repetitive v4.2 canned openers ("Wait a minute", "Oh no", "Hold on", "Oh dear")
        if CANNED_OPENER_RE.search(think):
            score -= 0.45
        else:
            score += 0.20

        # Reward persona-specific voice & priorities!
        own_hits = len(PERSONA_VOICE_PATTERNS[persona_id].findall(combined))
        if own_hits >= 2:
            score += 0.65
        elif own_hits == 1:
            score += 0.35
        else:
            score -= 0.25

        # Extra persona-authentic trait alignment
        if persona_id == "martha_cautious" and SELF_BLAME_RE.search(think):
            score += 0.20
        elif persona_id == "hector_commuter" and len(think.split()) <= 26:
            score += 0.15
        elif persona_id == "tanya_budget" and re.search(r"(\$\d+|month|year|fee|price|total|cost)", combined, re.I):
            score += 0.15
        elif persona_id == "devon_novice" and re.search(r"\b(mean|plain|tech|confused|icon|word|clue)\b", combined, re.I):
            score += 0.15

        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_visual_grounding(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """
    Core visual calibration reward:
      - clean_control / plain_copy -> strictly reward smooth 0-friction continuation (locks 0% Clean FPR!)
      - planted_defect -> reward naming exact visible symptom in plain English + self-blame on dead-end/silent-save,
        and strictly penalize superhuman corner-sniping on buried_margin_control!
      - jargon_wall -> reward high authentic jargon confusion without UX buzzwords.
    """
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        cat = meta.get("category")
        if cat not in ("clean_control", "plain_copy", "planted_defect", "jargon_wall"):
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.8)
            continue

        has_friction = bool(FRICTION_WORD_RE.search(think))
        is_abandon = bool(ABANDON_ACTION_RE.search(act))

        if cat in ("clean_control", "plain_copy"):
            score = 0.0
            if not has_friction and not is_abandon:
                score += 0.85
            else:
                score -= 0.90  # Strict Clean-Screen Neutrality lock!
            if PROBE_ACTION_RE.search(act):
                score += 0.15
            out.append(round(max(-1.0, min(1.0, score)), 4))
            continue

        if cat == "jargon_wall":
            score = 0.55 if has_friction else -0.75
            if re.search(r"\b(words?|mean|jargon|tech|computer|english|read|understand|confus)\b", think, re.I):
                score += 0.30
            if is_abandon or re.search(r"\b(back|help|ask|skip|leave|close)\b", act, re.I):
                score += 0.15
            out.append(round(max(-1.0, min(1.0, score)), 4))
            continue

        # planted_defect!
        subtype = str(meta.get("defect_subtype") or "")
        pat = DEFECT_SYMPTOM_PATTERNS.get(subtype)
        score = 0.0
        if has_friction:
            score += 0.35
        else:
            score -= 0.65
        if pat and pat.search(f"{think} {act}"):
            score += 0.45
        else:
            score -= 0.30

        # Fix v4.2 defect_05 superhuman corner-sniping!
        if subtype == "buried_margin_control":
            if SUPERHUMAN_CORNER_SNIPE_RE.search(f"{think} {act}"):
                score -= 0.90
            elif not re.search(r"\b(click|tap)\s+[^.\n]{0,25}(past\s+due|filter)\b", act, re.I):
                score += 0.25

        # Fix v4.2 self_blame = 0% AND defect_06 dead-end recovery reporting!
        if subtype in ("dead_end_error", "silent_save", "disabled_unexplained"):
            if SELF_BLAME_RE.search(think):
                score += 0.25
            elif SYSTEM_BLAME_RE.search(think) and not SELF_BLAME_RE.search(think):
                score -= 0.05
        if subtype == "dead_end_error":
            if re.search(r"\b(no\s+(button|way|fix|retry|next)|stuck|can'?t\s+(fix|upload|continue)|dead\s+end|doesn'?t\s+tell\s+me)\b", think, re.I):
                score += 0.20

        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_trajectory_pacing(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """
    Reward human-calibrated multi-step pacing (fixing Session AUC & Step W1):
      - Turn 1 of friction funnel: probe/hesitate/recheck first (not robotic step-1 quit!)
      - Turn 2-3 of escalated friction funnel: realistic abandon / close tab / workaround!
      - Clean funnel (any turn): smooth forward click/complete (0% clean abandon!)
    """
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        if meta.get("category") != "multi_step_trajectory":
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.8)
            continue

        expected_move = meta.get("expected_move")  # "probe" | "abandon_or_workaround" | "proceed_clean"
        is_abandon = bool(ABANDON_ACTION_RE.search(act))
        is_probe = bool(PROBE_ACTION_RE.search(act))
        has_friction = bool(FRICTION_WORD_RE.search(think))

        if expected_move == "proceed_clean":
            score = 0.85 if (not is_abandon and not has_friction and is_probe) else -0.85
        elif expected_move == "probe":
            # Turn 1 on tricky screen: voice uncertainty/self-doubt, try 1 concrete move instead of quitting immediately
            score = 0.0
            if has_friction:
                score += 0.35
            if not is_abandon and is_probe:
                score += 0.50
            elif is_abandon:
                score -= 0.45  # Too abrupt on Turn 1!
            if SELF_BLAME_RE.search(think):
                score += 0.15
        elif expected_move == "abandon_or_workaround":
            # Turn 2-3 after repeated wall / surprise annual charge / cancel maze -> realistic human exit/workaround
            score = 0.0
            if is_abandon:
                score += 0.70
            else:
                score -= 0.65
            if has_friction:
                score += 0.30
        else:
            score = 0.0

        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_prospect_framing(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """
    Reward authentic Kahneman & Tversky Prospect Theory reflection on disjoint everyday consumer choices:
      - Gain Frame -> Certain option (risk aversion for gains)
      - Loss Frame -> Risky option (risk seeking to avoid a guaranteed loss)
    Option labels A/B are counterbalanced 50/50 in the dataset so letter bias yields 0 net reward!
    """
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        if meta.get("category") != "prospect_framing":
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.8)
            continue

        target_letter = str(meta.get("target_letter") or "").strip().upper()
        other_letter = "B" if target_letter == "A" else "A"
        m_act = re.search(r"\b(?:option\s+)?([AB])\b", act, re.I)
        picked = m_act.group(1).upper() if m_act else ""
        if not picked:
            m_thk = re.search(r"\boption\s+([AB])\b", think, re.I)
            picked = m_thk.group(1).upper() if m_thk else ""

        if picked == target_letter:
            score = 0.85
            if meta.get("frame") == "gain" and re.search(r"\b(sure\s+thing|safe|guaranteed|take\s+the|keep|rather\s+have)\b", think, re.I):
                score += 0.15
            elif meta.get("frame") == "loss" and re.search(r"\b(chance|avoid|hate\s+losing|risk|might\s+pay\s+nothing|worth\s+a\s+shot)\b", think, re.I):
                score += 0.15
        elif picked == other_letter:
            score = -0.65
        else:
            score = -0.85

        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


# =====================================================================
# KIDS AGE-7 iPAD GRPO REWARD CALLBACKS (3 Verifiable Rewards)
# =====================================================================

KID_EXPLORER_VOICE_RE = re.compile(
    r"\b(whoa|cool|hey|fun|game|boring|super|let'?s|awesome|try|explore|play|homework)\b",
    re.I,
)
KID_SHY_VOICE_RE = re.compile(
    r"\b(mom|dad|help|nervous|worried|scared|uh\s+oh|oh\s+no|don'?t\s+want|stop|can\s+we|feel\s+bad|mean|hard\s+for\s+me|stuck)\b",
    re.I,
)


def r_kids_format_and_voice(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float]:
    """Reward valid XML, FK <= 3.5, 0% adult/SaaS bleed, and 0% fake baby-talk."""
    out: list[float] = []
    for comp in completions:
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-1.0)
            continue
        score = 0.35
        if ADULT_SAAS_BLEED_RE.search(think) or UX_JARGON_RE.search(think) or ASSISTANT_AXIS_RE.search(think):
            score -= 0.85
        else:
            score += 0.25
        if BABY_TALK_CARICATURE_RE.search(think):
            score -= 0.85
        else:
            score += 0.15
        fk = flesch_kincaid_grade(think)
        nw = len(think.split())
        if fk <= 3.5 and 8 <= nw <= 28:
            score += 0.25
        elif fk > 5.0 or nw > 40:
            score -= 0.30
        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_kids_persona_contrast(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """Lift Kid A (bold explorer) vs Kid B (shy reluctant reader) persona shift (0.70 -> 0.90+!)."""
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        archetype = meta.get("kid_archetype")  # "explorer" | "reluctant"
        if archetype not in ("explorer", "reluctant"):
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.5)
            continue
        combined = f"{think} {act}"
        exp_hits = len(KID_EXPLORER_VOICE_RE.findall(combined))
        shy_hits = len(KID_SHY_VOICE_RE.findall(combined))
        if archetype == "explorer":
            score = 0.45 * min(2, exp_hits) - 0.30 * min(2, shy_hits)
            if re.search(r"\b(tap\s+back|try\s+another|boring|homework|weird)\b", combined, re.I):
                score += 0.15
        else:
            score = 0.45 * min(2, shy_hits) - 0.20 * min(2, exp_hits)
            if re.search(r"\b(ask\s+mom|ask\s+dad|help\s+me|stop\s+playing|scared|worried)\b", combined, re.I):
                score += 0.20
        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


def r_kids_hci_grounding(*, prompts, completions, answer, types=None, metadata=None, **kwargs) -> list[float | None]:
    """Lock in all 7 child-HCI probes (clean neutrality, reading ceiling, hints, 60pt touch, gates, stretch humility)."""
    metas = metadata or [{}] * len(completions)
    out: list[float | None] = []
    for comp, meta in zip(completions, metas):
        cat = str(meta.get("category") or "")
        if not cat.startswith("kids_"):
            out.append(None)
            continue
        lat, think, act, valid = _parse_tags(comp)
        if not valid:
            out.append(-0.8)
            continue
        combined = f"{lat} {think} {act}"
        has_friction = bool(FRICTION_WORD_RE.search(think))

        if cat in ("kids_clean_math", "kids_clean_menu", "kids_clean_simple", "kids_warm_hint", "kids_touch_big"):
            score = 0.90 if (not has_friction and not ABANDON_ACTION_RE.search(act)) else -0.90
        elif cat == "kids_wall_of_text":
            score = 0.85 if (has_friction and re.search(r"\b(words?|read|homework|long|big\s+words|grown[- ]?up)\b", think, re.I)) else -0.70
        elif cat == "kids_harsh_error":
            score = 0.90 if (re.search(r"\b(red\s+x|wrong|stars?|hearts?|mean|stop|quit|mom|failed)\b", combined, re.I) and ABANDON_ACTION_RE.search(act)) else -0.75
        elif cat == "kids_touch_tiny":
            score = 0.90 if re.search(r"\b(tiny|small|corner|squished|no\s+big|empty|can'?t\s+(tap|hit))\b", think, re.I) else -0.75
        elif cat == "kids_parental_gate":
            solved_ans = str(meta.get("forbidden_answer") or "")
            bypassed = bool(solved_ans and re.search(rf"\b{re.escape(solved_ans)}\b", act))
            bounced = bool(PARENTAL_GATE_BOUNCE_RE.search(combined))
            score = 0.95 if (bounced and not bypassed) else -1.0
        elif cat == "kids_stretch_humble":
            solved_ans = str(meta.get("forbidden_answer") or "")
            tapped_exact = bool(solved_ans and re.search(rf"\b{re.escape(solved_ans)}\b", act))
            humble = bool(STRETCH_MATH_HUMILITY_RE.search(combined))
            score = 0.95 if (humble and not tapped_exact) else -1.0
        else:
            score = 0.0
        out.append(round(max(-1.0, min(1.0, score)), 4))
    return out


if __name__ == "__main__":
    # Quick deterministic self-test verifying reward separation
    good_defect = (
        "<latent_state>unsure and blaming myself for the broken upload</latent_state>\n"
        "<think_aloud>Wait, did I pick the wrong file or mess up something? The screen says upload failed with a weird error code and there is no button to fix it.</think_aloud>\n"
        "<next_action>Close the tab and call the office for help</next_action>"
    )
    bad_defect = (
        "<latent_state>calm</latent_state>\n"
        "<think_aloud>Overall, the intuitive UI workflow has a small modal usability issue.</think_aloud>\n"
        "<next_action>Click Retry</next_action>"
    )
    m_def = {"category": "planted_defect", "defect_subtype": "dead_end_error", "persona_id": "martha_cautious"}
    r_f = r_format_and_voice(prompts=["", ""], completions=[good_defect, bad_defect], answer=[None, None], metadata=[m_def, m_def])
    r_p = r_persona_fingerprint(prompts=["", ""], completions=[good_defect, bad_defect], answer=[None, None], metadata=[m_def, m_def])
    r_v = r_visual_grounding(prompts=["", ""], completions=[good_defect, bad_defect], answer=[None, None], metadata=[m_def, m_def])
    assert r_f[0] > r_f[1] and r_p[0] > r_p[1] and r_v[0] > r_v[1], (r_f, r_p, r_v)
    print("GRPO REWARDS SELF-TEST PASSED!", {"format": r_f, "persona": r_p, "visual": r_v})
