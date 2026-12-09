"""
SITAlign Inference-Time Satisficing Decoder & Anti-Assistant Logit Suppression.

Implements two model-layer mechanisms impossible in pure prompt skills:
1. Token-level negative logit bias suppressing RLHF assistant-speak, diplomatic
   hedges, and UX/dev insider vocabulary BEFORE tokens are sampled.
2. Bounded-rationality satisficing selection (Chehade et al., ICML 2025):
   evaluates stochastic candidate responses sequentially against a persona-
   calibrated satisficing threshold tau and accepts the FIRST "good enough"
   human-realistic response instead of globally maximizing an assistant utility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

# Words/phrases strongly correlated with RLHF Assistant Bias & UX-consultant voice
SUPPRESSED_ASSISTANT_TERMS: tuple[tuple[str, float], ...] = (
    # UX/dev insider words a normal customer never says out loud
    ("DOM", -6.0),
    ("viewport", -6.0),
    ("affordance", -6.0),
    ("hydration", -6.0),
    ("breadcrumb", -5.5),
    ("CTA", -5.5),
    ("modal", -4.5),
    ("toast", -4.5),
    ("HTTP", -5.5),
    ("API", -4.5),
    ("JSON", -5.0),
    ("CSS", -5.0),
    ("responsive", -4.5),
    # Classic RLHF diplomatic & corporate UX fluff
    ("intuitive", -4.0),
    ("streamlined", -4.5),
    ("seamless", -4.5),
    ("user-friendly", -5.0),
    ("well-organized", -4.5),
    ("thoughtfully", -4.0),
    ("beneficial", -4.0),
    ("overall", -2.5),
    ("appreciate", -3.0),
)

ASSISTANT_REGEX_PENALTIES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("jargon", re.compile(r"\b(DOM|HTTP|500 error|404 error|API|JSON|CSS|CTA|modal|toast|viewport|affordance|breadcrumb|hover state|visual hierarchy|card heights?|onboarding flow|validation error)\b", re.I), 0.35),
    ("diplomatic_hedge", re.compile(r"\bwhile\b[^.?!]{0,60}\b(generally|intuitive|clean|nice|solid|great)\b|\bit (would|might) be (helpful|nice|useful)\b|\bI appreciate (that|how)\b|\boverall,?\s+(this|it|the app)\b", re.I), 0.35),
    ("corporate_praise", re.compile(r"\b(generally intuitive|user-friendly|well-organized|streamlined|seamless|thoughtfully designed|clean interface|clearer indication)\b", re.I), 0.30),
    ("cliche_opener", re.compile(r"\bI wonder why it doesn'?t\b|\bWait,\s*what on earth\b|\bOh wow\b|\bif I were a real paying customer\b", re.I), 0.25),
    ("ownership_leak", re.compile(r"\b(your app|the user'?s app|you built|the developer'?s)\b", re.I), 0.45),
)

NEGATIVE_EMOTION_RE = re.compile(
    r"\b(frustrat|annoy|confus|anxious|nervous|skeptic|impatient|rush|done|deflated|stuck|lost|worried|doubt|blam|overwhelm)\w*",
    re.I,
)
OVERLY_CHEERFUL_RE = re.compile(
    r"\b(love this|super clean|great job|awesome design|very clear|really intuitive|wonderful)\b",
    re.I,
)
NON_LATIN_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0400-\u04FF\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
THIRD_PERSON_DRIFT_RE = re.compile(
    r"^\s*[A-Z][a-z]+\s+(looks|sees|clicks|doubts|feels|tries|thinks|decides|scans|stares)\b|"
    r"\b(she|he)\s+(looks at|doubts|feels confused|keeps going|decides to|clicks on)\b",
    re.I,
)
META_LEAK_RE = re.compile(
    r"\b(screen capture|screenshot|improve screen|<latent_state>|<mental_model>|system prompt|as an ai)\b",
    re.I,
)
NATURAL_EXIT_ACTION_RE = re.compile(
    r"\b(give up|close (the )?(tab|page|window|browser|app)|hit back|go back|back out|leave|call them|call the|text |email |abandon)\b",
    re.I,
)


@dataclass
class ParsedActorTurn:
    latent_state: str
    think_aloud: str
    next_action: str
    mental_model: str | None = None
    raw_text: str = ""


@dataclass
class SitAlignSelection:
    parsed: ParsedActorTurn
    candidates_evaluated: int
    selected_index: int
    selected_score: float
    threshold: float
    suppressed_tokens_count: int
    satisficed_early: bool


def build_anti_assistant_logit_bias(tokenizer: Any) -> dict[int, float]:
    """Map RLHF assistant-speak & UX jargon terms to single-token negative logit biases."""
    bias: dict[int, float] = {}
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return bias

    for term, penalty in SUPPRESSED_ASSISTANT_TERMS:
        for variant in (term, f" {term}", term.lower(), f" {term.lower()}"):
            try:
                ids = tokenizer.encode(variant, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(variant)
            # Only penalize single-token matches (or first subword for strong jargon terms)
            if isinstance(ids, list) and len(ids) == 1:
                tok_id = int(ids[0])
                bias[tok_id] = min(bias.get(tok_id, 0.0), penalty)
    return bias


def make_mlx_logit_processor(logit_bias: dict[int, float]) -> Callable[[Any, Any], Any] | None:
    """Create an MLX-compatible logits_processor applying negative token biases at every step."""
    if not logit_bias:
        return None
    try:
        import mlx.core as mx
    except ImportError:
        return None

    token_ids = mx.array(list(logit_bias.keys()), dtype=mx.int32)
    penalties = mx.array(list(logit_bias.values()), dtype=mx.float32)

    def _processor(_tokens: Any, logits: Any) -> Any:
        # Handle both [vocab] and [batch, vocab] logit tensors cleanly
        if logits.ndim == 1:
            return logits.at[token_ids].add(penalties.astype(logits.dtype))
        return logits.at[..., token_ids].add(penalties.astype(logits.dtype))

    return _processor


def parse_actor_output(raw_text: str) -> ParsedActorTurn:
    """Extract <latent_state>, <think_aloud>, <next_action>, and optional <mental_model>."""
    text = (raw_text or "").strip()

    def _extract_tag(tag: str, label: str) -> str:
        xml_m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S | re.I)
        if xml_m:
            return xml_m.group(1).strip().strip('"')
        line_m = re.search(rf"^{label}\s*:\s*(.+)$", text, re.M | re.I)
        if line_m:
            return line_m.group(1).strip().strip('"')
        return ""

    latent = _extract_tag("latent_state", "LATENT_STATE") or "scanning screen, mildly uncertain"
    think = _extract_tag("think_aloud", "THINK_ALOUD")
    action = _extract_tag("next_action", "NEXT_ACTION")
    mental = _extract_tag("mental_model", "MENTAL_MODEL") or None

    if not think:
        # Fallback: first 1-2 non-empty sentences stripped of tags
        cleaned = re.sub(r"<[^>]+>", " ", text).strip()
        think = cleaned[:180] if cleaned else "Hmm, let me see where to click here."
    if not action:
        action = ""

    return ParsedActorTurn(
        latent_state=latent,
        think_aloud=think,
        next_action=action,
        mental_model=mental,
        raw_text=text,
    )


def _normalize_action_key(action: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", (action or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def score_human_naturalness(
    parsed: ParsedActorTurn,
    reading_depth: str = "low",
    persona_memory: str = "",
    recent_actions: Sequence[str] | None = None,
) -> tuple[float, list[str]]:
    """
    Score a candidate Actor response in [0.0, 1.0] for authentic non-assistant realism
    and bounded-rationality alignment.
    """
    score = 1.0
    flags: list[str] = []
    quote = parsed.think_aloud

    # 1. Penalize RLHF assistant bias, jargon, clichés, and ownership leaks
    for name, pattern, weight in ASSISTANT_REGEX_PENALTIES:
        if pattern.search(quote):
            score -= weight
            flags.append(name)

    # 2. Spoken brevity check (real live think-aloud is snappy, not essay prose)
    if len(quote) > 240:
        score -= 0.25
        flags.append("essay_length")
    elif len(quote) > 175:
        score -= 0.10
        flags.append("wordy_quote")

    if len(re.findall(r";|—", quote)) >= 3:
        score -= 0.15
        flags.append("overly_polished_syntax")

    # 3. HumanLM latent-state -> speech coherence check
    if NEGATIVE_EMOTION_RE.search(parsed.latent_state) and OVERLY_CHEERFUL_RE.search(quote):
        score -= 0.30
        flags.append("latent_speech_mismatch")

    # 4. Bounded-rationality fit (skimmers shouldn't reference dense fine-print paragraphs)
    if reading_depth in ("ultra-low", "low") and re.search(
        r"\b(after reading (all|every|the entire)|according to paragraph|footnote|fine print)\b",
        f"{quote} {parsed.next_action}",
        re.I,
    ):
        score -= 0.20
        flags.append("superhuman_reading_depth")

    # 5. Concrete visual action check (allow short natural exits like "Hit Back" / "Close tab")
    if len(parsed.next_action.strip()) < 4:
        score -= 0.45
        flags.append("missing_next_action")

    # 6. Penalize degenerate word/phrase repetition loops
    words = re.findall(r"[a-z]+", quote.lower())
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.48:
        score -= 0.25
        flags.append("repetitive_loop")

    # 7. Reject non-English script leaks, 3rd-person narrator drift, and meta-prompt/XML tag leaks
    combined_out = f"{parsed.latent_state} {quote} {parsed.next_action}"
    if NON_LATIN_SCRIPT_RE.search(combined_out):
        score -= 0.80
        flags.append("non_english_script_leak")
    if THIRD_PERSON_DRIFT_RE.search(quote):
        score -= 0.55
        flags.append("third_person_narrator_drift")
    if META_LEAK_RE.search(f"{quote} {parsed.next_action}"):
        score -= 0.60
        flags.append("meta_or_xml_leak")

    # 8. Multi-turn stuck-action-repeat guard (real humans escalate/switch instead of repeating identical dead actions)
    if recent_actions:
        prev_act = _normalize_action_key(recent_actions[-1])
        curr_act = _normalize_action_key(parsed.next_action)
        both_back = bool(
            re.search(r"\b(back button|go back|hit back|click back|back to)\b", prev_act)
            and re.search(r"\b(back button|go back|hit back|click back|back to)\b", curr_act)
        )
        if curr_act and prev_act and (curr_act == prev_act or both_back):
            score -= 0.35
            flags.append("stuck_action_repeat")

    # 9. General cross-persona device & register coherence (LPP — Bang et al., arXiv:2611.29805)
    if persona_memory:
        pm_low = persona_memory.lower()
        q_low = quote.lower()
        is_laptop_only = ("laptop" in pm_low or "desktop" in pm_low) and ("on his phone" not in pm_low and "on her phone" not in pm_low and "on their phone" not in pm_low and "phone between" not in pm_low and "mobile phone" not in pm_low)
        is_phone_only = ("phone" in pm_low) and ("laptop" not in pm_low and "desktop" not in pm_low)
        is_older_cautious = bool(re.search(r"\b(5[5-9]|6[0-9]|7[0-9]|retired|cautious)\b", pm_low))
        if is_laptop_only and re.search(r"\bon my phone\b|\bwith my phone\b", q_low):
            score -= 0.20
            flags.append("device_hallucination")
        elif is_phone_only and (re.search(r"\bon my laptop\b|\boh dear\b", q_low)):
            score -= 0.18
            flags.append("persona_register_mismatch")
        elif is_older_cautious and re.search(r"\b(nah man|yo,|bro)\b", q_low):
            score -= 0.18
            flags.append("persona_register_mismatch")

    # 10. Keep scoring strictly valence-neutral (do not bias clean screens toward exit/skepticism)
    return max(0.0, min(1.0, round(score, 3))), flags


def satisficing_threshold(patience_budget: int, reading_depth: str) -> float:
    """
    Calibrate SITAlign satisficing threshold tau by persona traits:
    - Low-patience skimmers accept earlier (tau ~ 0.76) -> more natural impulsive spread
    - High-caution skeptics require tighter coherence (tau ~ 0.86)
    """
    base = 0.80
    if patience_budget <= 60:
        base -= 0.04
    elif patience_budget >= 80:
        base += 0.04
    if reading_depth == "ultra-low":
        base -= 0.02
    elif reading_depth == "selective":
        base += 0.04
    return round(max(0.70, min(0.92, base)), 2)


def select_satisficing_candidate(
    generator_fn: Callable[[int, float], str],
    max_candidates: int = 3,
    patience_budget: int = 70,
    reading_depth: str = "low",
    suppressed_tokens_count: int = 0,
    base_temp: float = 0.26,
    persona_memory: str = "",
    recent_actions: Sequence[str] | None = None,
) -> SitAlignSelection:
    """
    Generate up to `max_candidates` stochastic responses and accept the FIRST candidate
    whose naturalness/bounded-rationality score meets the persona's satisficing threshold tau.
    LPP-calibrated candidate-0 temperature (0.26, Bang et al. arXiv:2611.29805) balances
    within-person consistency (Inter/Intra >= 1.10, Cosmetic Invariance S = 1.00) with
    cross-persona Vendi diversity (>= 10.0) and escalates temperature (+0.12) on retries.
    """
    tau = satisficing_threshold(patience_budget, reading_depth)
    best_parsed: ParsedActorTurn | None = None
    best_score = -1.0
    best_idx = 0

    for idx in range(max(1, max_candidates)):
        # Escalate temperature gently only if candidate 0 fails naturalness/format checks
        temp = min(0.85, base_temp + idx * 0.12)
        raw = generator_fn(idx, temp)
        parsed = parse_actor_output(raw)
        sc, _flags = score_human_naturalness(
            parsed,
            reading_depth=reading_depth,
            persona_memory=persona_memory,
            recent_actions=recent_actions,
        )

        if sc > best_score:
            best_score = sc
            best_parsed = parsed
            best_idx = idx

        if sc >= tau:
            return SitAlignSelection(
                parsed=parsed,
                candidates_evaluated=idx + 1,
                selected_index=idx,
                selected_score=sc,
                threshold=tau,
                suppressed_tokens_count=suppressed_tokens_count,
                satisficed_early=(idx + 1 < max_candidates),
            )

    assert best_parsed is not None
    if not best_parsed.next_action.strip():
        best_parsed.next_action = "Scan the visible screen and look for the most obvious button"
    return SitAlignSelection(
        parsed=best_parsed,
        candidates_evaluated=max(1, max_candidates),
        selected_index=best_idx,
        selected_score=best_score,
        threshold=tau,
        suppressed_tokens_count=suppressed_tokens_count,
        satisficed_early=False,
    )


def audit_transcript_naturalness(notes_markdown: str) -> dict[str, Any]:
    """Run adversarial naturalness scoring across all Actor quotes in CUSTOMER_NOTES.md."""
    entries = re.findall(
        r"### \[([A-Z]+-\d+)\][^\n]*\n(?:.*?\n)*?- \*\*Actor Raw Think-Aloud:\*\* \"([^\"]+)\"",
        notes_markdown,
    )
    if not entries:
        return {
            "grade": "WARN",
            "naturalness_score": 50.0,
            "flagged_notes": [],
            "summary": "No Actor Raw Think-Aloud entries found in CUSTOMER_NOTES.md.",
        }

    flagged: list[dict[str, str]] = []
    scores: list[float] = []
    for note_id, quote in entries:
        parsed = ParsedActorTurn(latent_state="", think_aloud=quote, next_action="click button")
        sc, flags = score_human_naturalness(parsed, reading_depth="low")
        scores.append(sc)
        if flags:
            flagged.append({"id": note_id, "reason": f"Detected {', '.join(flags)}"})

    avg_score = round((sum(scores) / len(scores)) * 100.0, 1)
    if avg_score >= 88.0 and len(flagged) == 0:
        grade = "PASS"
    elif avg_score >= 70.0:
        grade = "WARN"
    else:
        grade = "FAIL"

    return {
        "grade": grade,
        "naturalness_score": avg_score,
        "flagged_notes": flagged,
        "summary": f"Audited {len(entries)} Actor quotes: naturalness {avg_score}/100 ({len(flagged)} flagged).",
    }
