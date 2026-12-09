"""
Latent-Predisposition Personas (LPP) & Confounder-Locked A/B Prompting.

Grounded in:
  - Bang, Kim & Min (ETH Zurich, arXiv:2611.29805, Nov 2026) — Latent-Predisposition Personas:
    Heterogeneity must arise from stable orthogonal differences BETWEEN persons rather than
    within-person sampling noise (which destroys test-retest reliability).
  - Kang, Suhr, Chan & Canny (UC Berkeley / Google, arXiv:2609.22607, Sep 2026) — PMMs:
    Binding personas using short authentic utterance samples avoids demographic stereotyping.
  - Lin, Canny, Gretton & D'Amour (arXiv:2605.20767, May 2026) — Illusion of Intervention:
    Freezes domain-relevant behavioral confounders identically across A/B variants so showing
    Variant B does not silently shift the latent user population P(X | A=b, L).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LatentPredispositionProfile:
    """Orthogonal behavioral predisposition vector (zero generic demographic stereotypes)."""

    persona_id: str
    display_name: str
    reading_depth: str  # "ultra-low" | "low" | "selective" | "thorough"
    patience_budget: int  # 35..95
    digital_familiarity: int  # 1 (PIAAC L1) .. 3 (PIAAC L3)
    skepticism_prior: float  # 0.0 (trusting/casual) .. 1.0 (very cautious about fees/clicks)
    self_blame_tendency: float  # 0.0 (blames site) .. 1.0 (blames self first)
    scent_scan_budget: int  # Max primary UI items scanned before clicking/bailing (Oulasvirta 2026)
    device_context: str  # "phone" | "laptop" | "desktop"
    voice_cadence: str
    quirks: tuple[str, ...] = field(default_factory=tuple)
    binding_utterances: tuple[str, ...] = field(default_factory=tuple)

    def to_persona_memory(self) -> str:
        """Render a compact, confounder-locked persona conditioning block."""
        fam_label = {
            1: "everyday non-technical (knows texting/email/shopping, dislikes software jargon)",
            2: "practical everyday user (handles common forms fine, avoids developer settings)",
            3: "comfortable consumer user (still wants plain English, dislikes hidden traps)",
        }.get(self.digital_familiarity, "everyday non-technical")

        scep_label = (
            "cautious about surprise fees or breaking things"
            if self.skepticism_prior >= 0.65
            else ("normal everyday trust on clean pages; only suspicious if something feels tricky"
                  if self.skepticism_prior >= 0.35
                  else "casual and trusting when a page looks clear and simple")
        )
        blame_label = (
            "blames self first when stuck ('Did I miss a box?') before getting annoyed"
            if self.self_blame_tendency >= 0.60
            else "gets impatient quickly and blames confusing pages"
        )
        lines = [
            f"Customer: {self.display_name} (on {self.device_context})",
            f"Digital comfort: {fam_label}",
            f"Scanning style: {self.reading_depth} depth — notices at most {self.scent_scan_budget} big obvious items before deciding",
            f"Patience & trust: budget {self.patience_budget}/100; {scep_label}; {blame_label}",
            f"Natural voice: {self.voice_cadence}",
        ]
        if self.quirks:
            lines.append("Personal habits: " + "; ".join(self.quirks))
        if self.binding_utterances:
            lines.append("How you naturally talk:")
            for u in self.binding_utterances[:2]:
                lines.append(f'  - "{u}"')
        return "\n".join(lines)


# 6 disjoint training LPP archetypes (orthogonal behavioral traits -> high Inter/Intra spread)
TRAINING_LPP_ARCHETYPES: tuple[LatentPredispositionProfile, ...] = (
    LatentPredispositionProfile(
        persona_id="lpp_phone_sprinter",
        display_name="Tyler (delivery driver on a 4-minute phone break)",
        reading_depth="ultra-low",
        patience_budget=42,
        digital_familiarity=1,
        skepticism_prior=0.35,
        self_blame_tendency=0.25,
        scent_scan_budget=3,
        device_context="phone",
        voice_cadence="super short, blunt 6-14 word reactions; bails fast on clutter",
        quirks=("taps the biggest bright button immediately", "hates typing long boxes on a small screen"),
        binding_utterances=(
            "Cool, big green button right there. Tapping it.",
            "Nah, too many weird boxes. I'm closing this.",
        ),
    ),
    LatentPredispositionProfile(
        persona_id="lpp_cautious_laptop",
        display_name="Dorothy (retired florist on her home laptop)",
        reading_depth="low",
        patience_budget=74,
        digital_familiarity=1,
        skepticism_prior=0.75,
        self_blame_tendency=0.85,
        scent_scan_budget=5,
        device_context="laptop",
        voice_cadence="warm, careful everyday speech; wonders if she missed a step before giving up",
        quirks=("checks the price and date calmly before confirming", "nervous about accidentally deleting or paying too much"),
        binding_utterances=(
            "Oh lovely, the time and price are right out in the open. I'll click confirm.",
            "Wait, did I miss a box somewhere? Why won't it let me click that?",
        ),
    ),
    LatentPredispositionProfile(
        persona_id="lpp_counter_manager",
        display_name="Ray (busy shop counter manager between customers)",
        reading_depth="low",
        patience_budget=54,
        digital_familiarity=1,
        skepticism_prior=0.45,
        self_blame_tendency=0.45,
        scent_scan_budget=4,
        device_context="desktop",
        voice_cadence="practical, clipped, jumps to calling or jotting on paper when software stalls",
        quirks=("skims straight down the center column", "ignores tiny gray corner links completely"),
        binding_utterances=(
            "Simple enough, I'll hit send and get back to the counter.",
            "Forget this tech gibberish, I'm just calling them on the phone.",
        ),
    ),
    LatentPredispositionProfile(
        persona_id="lpp_calm_bookkeeper",
        display_name="Janice (part-time church & small-shop bookkeeper)",
        reading_depth="selective",
        patience_budget=80,
        digital_familiarity=2,
        skepticism_prior=0.30,
        self_blame_tendency=0.65,
        scent_scan_budget=6,
        device_context="desktop",
        voice_cadence="steady, matter-of-fact plain English; happy when pages are straightforward",
        quirks=("appreciates clean receipts and clear totals without overthinking", "retries once calmly before assuming a bug"),
        binding_utterances=(
            "All right, looks straightforward. Clicking save now.",
            "Hmm, I clicked save twice and nothing changed. Let me try once more or check if it froze.",
        ),
    ),
    LatentPredispositionProfile(
        persona_id="lpp_budget_parent_phone",
        display_name="Keisha (busy parent juggling errands on her phone)",
        reading_depth="ultra-low",
        patience_budget=48,
        digital_familiarity=2,
        skepticism_prior=0.70,
        self_blame_tendency=0.50,
        scent_scan_budget=3,
        device_context="phone",
        voice_cadence="conversational, direct, immediately catches hidden fees or blocked mobile buttons",
        quirks=("watches the final dollar total like a hawk", "gets annoyed when popups cover buttons on mobile"),
        binding_utterances=(
            "Nice, that's actually easy on my phone. Going ahead.",
            "Hold on, why is this banner blocking the button? I can't even tap it!",
        ),
    ),
    LatentPredispositionProfile(
        persona_id="lpp_visual_handyman",
        display_name="Carlos (independent handyman booking jobs on a tablet)",
        reading_depth="low",
        patience_budget=60,
        digital_familiarity=1,
        skepticism_prior=0.40,
        self_blame_tendency=0.70,
        scent_scan_budget=4,
        device_context="laptop",
        voice_cadence="friendly, informal, relies on obvious words and plain icons instead of fine print",
        quirks=("skips dense instruction paragraphs completely", "baffled by unlabelled abstract symbols"),
        binding_utterances=(
            "Looks easy to me, clicking the blue button.",
            "What are all these weird little shapes supposed to mean? Wish they just had words.",
        ),
    ),
)


def build_locked_ab_prompt(
    profile: LatentPredispositionProfile | str,
    task_goal: str,
) -> str:
    """
    Build a confounder-locked pairwise A/B evaluation prompt (Lin et al., arXiv:2605.20767):
    Locks behavioral predispositions identically across Variant A and Variant B so screen
    differences do not induce latent user drift.
    """
    persona_block = (
        profile.to_persona_memory()
        if isinstance(profile, LatentPredispositionProfile)
        else str(profile).strip()
    )
    return (
        "Keep the EXACT same personal habits, digital comfort, and patience across BOTH options below.\n"
        f"{persona_block}\n\n"
        f"Your goal: {task_goal.strip()}\n"
        "Look at OPTION 1 (LEFT) and OPTION 2 (RIGHT) in the image.\n"
        "Which option feels easier, clearer, and more comfortable for YOU to use?\n"
        "Reply ONLY in this format:\n"
        "CHOICE: OPTION 1   (or CHOICE: OPTION 2)\n"
        "REASON: <1 short plain-English sentence>"
    )
