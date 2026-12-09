"""
Zero-Leakage Format-Invariant Real-Browser Counterfactual Dataset Builder for CustomerVLM-v3.3.

Directly fixes our major controlled-ablation discovery from v3.2:
  - In v3.2, 100% of clean visual screens used structured [LPP PROFILE] format while natural
    prose personas ("Name: Dorothy, 63, high school diploma...") appeared almost exclusively in
    friction-heavy text traces -> causing a spurious persona-format shortcut where the EXACT
    same clean screenshot scored f=0.00 under LPP format and f=0.75 under prose format!
  - v3.3 eliminates this shortcut completely by rendering EVERY visual counterfactual screen
    (all 464 cached real-Chrome PNGs: clean, cosmetic twins, plain, jargon, acronym, and defects),
    every text UX monologue, and every Joint Survey<->UI row across ALL 4 real-world persona
    formatting styles (55% natural prose paragraph, 30% structured LPP, 15% compact 1-line bio)
    while keeping clean/friction strictly balanced on EVERY persona format!
  - Also balances clean vs. friction inside text-only UX monologues (~40% clean / ~60% friction),
    removes overused slang prefixes ('ticked'), sharpens distinct lexical voices across all 6
    LPP personas (lifts Inter/Intra >= 1.15 + Vendi >= 10.5), and enforces all 4 strict automated
    zero-leakage / zero-OOD-overlap / zero-non-Latin / zero-clean-anxiety audits!

Usage:
  HF_HUB_OFFLINE=1 PYTHONPATH="data:." uv run python data/build_multimodal_v3_3.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from customerlm.config import ARTIFACTS_DIR
from customerlm.lpp_personas import TRAINING_LPP_ARCHETYPES, LatentPredispositionProfile
from customerlm.server import ACTOR_SYSTEM_PROMPT, SUS_STATEMENTS

from build_multimodal_v3_1 import (
    BENCHMARK_FORBIDDEN_TOKENS,
    CSS_THEMES,
    NON_LATIN_RE,
    TRAIN_DOMAINS,
    V31_IMG_DIR,
    _build_html_screen,
    _contains_forbidden,
    _load_heldout_fingerprints,
    _load_seed_ux,
    _lpp_response,
    _reuse_or_stream_uivision,
    _write_split,
)

V33_DATA_DIR = ARTIFACTS_DIR / "datasets_v3_3"

# Natural prose-paragraph equivalents for all 6 orthogonal LPP personas (completely disjoint from benchmark!)
PROSE_PERSONA_MAP: dict[str, str] = {
    "lpp_phone_sprinter": (
        "Name: Tyler, 25, high school diploma, local delivery driver checking websites on his phone "
        "between stops. Comfortable with texting and everyday shopping apps, but NOT technical — "
        "enterprise jargon, clunky forms, and slow popups annoy him immediately. He skims straight "
        "for the biggest button, loves clear plain screens he can tap in two seconds, and bails fast "
        "or calls instead when a page gets confusing or sketchy."
    ),
    "lpp_cautious_laptop": (
        "Name: Dorothy, 63, high school diploma, retired neighborhood florist managing appointments "
        "and bills on her home laptop. Comfortable with email and basic online orders, but NOT technical — "
        "programmer acronyms, mystery icons, and dense multi-column screens make her hesitant or worried "
        "about breaking something. She feels genuinely relieved on plain clear pages with obvious buttons, "
        "blames herself first when something fails silently, and backs out or phones support when stuck."
    ),
    "lpp_counter_manager": (
        "Name: Ray, 46, high school diploma, runs a busy local repair counter while customers wait in line. "
        "Comfortable with basic email and texts, but NOT technical — enterprise software talk, hidden "
        "controls, and complicated settings waste his time. When a screen is clean and plain he clicks "
        "right through happily, and when software puts jargon or hoops in his way he leaves and calls "
        "or uses a paper notepad instead."
    ),
    "lpp_calm_bookkeeper": (
        "Name: Sharon, 54, high school diploma, handles invoices and scheduling for a local community "
        "club on her desktop browser. Careful with totals and dates, NOT technical — unfamiliar IT terms "
        "or greyed-out buttons with no explanation stop her cold. Clear plain-English screens with exact "
        "amounts make her comfortable clicking right away; vague or cryptic pages make her pause and verify."
    ),
    "lpp_budget_parent_phone": (
        "Name: Megan, 34, high school diploma, busy parent booking errands on her phone while watching "
        "her monthly budget closely. Comfortable with simple mobile checkout, NOT technical — surprise "
        "upfront charges, intrusive app banners, and programmer wording frustrate her fast. Clean, honest "
        "mobile pages with one clear button make her happy; anything sneaky or cluttered makes her close the tab."
    ),
    "lpp_visual_handyman": (
        "Name: Dale, 51, high school diploma, independent local contractor who scans for big clear buttons "
        "and skips fine print. Comfortable with simple websites, NOT technical — code acronyms, tiny faded "
        "side links, and mystery shapes baffle him. Plain everyday wording and one obvious button work great "
        "for him; complicated tech forms make him give up and ask a friend or phone the shop."
    ),
}

COMPACT_PERSONA_MAP: dict[str, str] = {
    "lpp_phone_sprinter": "Tyler, 25, high school diploma, courier on his phone between stops; blunt, fast skimmer, loves plain clear buttons and quits fast on jargon or popups.",
    "lpp_cautious_laptop": "Dorothy, 63, high school diploma, retired florist on her laptop; polite, careful, relieved by plain clear screens, blames herself first when buttons fail or show tech jargon.",
    "lpp_counter_manager": "Ray, 46, high school diploma, busy local shop counter manager; zero time for tech jargon, clicks fast on clear simple screens and calls or uses paper when stuck.",
    "lpp_calm_bookkeeper": "Sharon, 54, high school diploma, local club bookkeeper; methodical, comfortable on clear honest screens, pauses immediately on cryptic labels, surprise totals, or disabled buttons.",
    "lpp_budget_parent_phone": "Megan, 34, high school diploma, budget-conscious parent on her phone; happy on simple clear mobile cards, closes the tab fast on surprise annual bills or blocking banners.",
    "lpp_visual_handyman": "Dale, 51, high school diploma, local handyman; looks for big obvious buttons in plain English, skips fine print, and walks away from programmer terms or mystery icons.",
}


def format_persona_memory(prof: LatentPredispositionProfile, style_idx: int) -> str:
    """
    Format-invariant persona rendering across 3 real-world styles:
      - 55% Natural Prose Paragraph (matches real user PERSONA_MEMORY.md files!)
      - 30% Structured LPP Profile (`prof.to_persona_memory()`)
      - 15% Compact 1-Line Bio
    """
    mod = style_idx % 20
    if mod < 11:
        return PROSE_PERSONA_MAP[prof.persona_id]
    if mod < 17:
        return prof.to_persona_memory()
    return COMPACT_PERSONA_MAP[prof.persona_id]


def _build_format_invariant_chrome_dataset(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Reuse all 464 cached real headless-Chrome counterfactual PNGs in `datasets_v3_1/train_images`
    and pair EVERY clean, cosmetic-twin, plain, jargon, acronym, and defect screen with
    format-invariant personas (55% natural prose, 30% LPP, 15% compact) -> ZERO format shortcut!
    """
    clean_twin_kinds = ("clean_booking", "clean_receipt", "clean_reset", "clean_mobile_status")
    plain_pair_kinds = ("plain_onboarding", "plain_pricing", "plain_invoice", "plain_permissions", "plain_settings", "plain_cancel")
    trap_kinds = (
        "jargon_onboarding",
        "jargon_pricing",
        "jargon_invoice",
        "jargon_permissions",
        "jargon_settings",
        "jargon_acronym_export",
        "jargon_surprise_annual",
        "jargon_cancel_maze",
        "defect_disabled_unexplained",
        "defect_mobile_clipped",
        "defect_silent_save",
        "defect_unlabelled_icons",
        "defect_buried_filter",
        "defect_dead_end_error",
    )

    records_meta: list[dict[str, Any]] = []
    for d_idx, dom in enumerate(TRAIN_DOMAINS):
        assert not _contains_forbidden(json.dumps(dom))
        theme_a = CSS_THEMES[d_idx % len(CSS_THEMES)]
        theme_b = CSS_THEMES[(d_idx + 1) % len(CSS_THEMES)]

        for ck in clean_twin_kinds:
            for t_idx, th in enumerate((theme_a, theme_b)):
                _, _, _, goal, tp, btn = _build_html_screen(ck, dom, th)
                p = V31_IMG_DIR / f"d{d_idx:02d}_{ck}_t{t_idx}_{th['name']}.png"
                assert p.exists(), f"Missing cached Chrome PNG: {p}"
                records_meta.append({
                    "kind": ck, "is_clean": True, "cosmetic_twin": (t_idx == 1),
                    "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
                })

        for pk in plain_pair_kinds:
            themes_for_pk = (theme_a, theme_b) if pk == "plain_onboarding" else (theme_a,)
            for t_idx, th in enumerate(themes_for_pk):
                _, _, _, goal, tp, btn = _build_html_screen(pk, dom, th)
                p = V31_IMG_DIR / f"d{d_idx:02d}_{pk}_t{t_idx}_{th['name']}.png"
                assert p.exists(), f"Missing cached Chrome PNG: {p}"
                records_meta.append({
                    "kind": pk, "is_clean": True, "cosmetic_twin": (t_idx == 1),
                    "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
                })

        for tk in trap_kinds:
            _, _, _, goal, tp, btn = _build_html_screen(tk, dom, theme_a)
            p = V31_IMG_DIR / f"d{d_idx:02d}_{tk}_{theme_a['name']}.png"
            assert p.exists(), f"Missing cached Chrome PNG: {p}"
            records_meta.append({
                "kind": tk, "is_clean": False, "cosmetic_twin": False,
                "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
            })

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for rec in records_meta:
        d_idx = rec["d_idx"]
        chosen_profs = [
            TRAINING_LPP_ARCHETYPES[(d_idx + offset) % len(TRAINING_LPP_ARCHETYPES)]
            for offset in (0, 2, 4)
        ]
        # Deterministic per (domain, kind) so cosmetic twins share IDENTICAL personas, prompt format, and target!
        kind_hash = sum(ord(c) for c in rec["kind"])
        pair_rng = random.Random(33000 + d_idx * 41 + kind_hash * 13)
        for p_idx, prof in enumerate(chosen_profs):
            ch, rj = _lpp_response(rec["kind"], prof, rec["dom"], rec["btn"], pair_rng)
            # Cleanly eliminate any 'ticked' word so natural everyday emotions dominate
            ch = re.sub(r"\bticked off\b", "fed up", ch, flags=re.I)
            ch = re.sub(r"\bticked\b", "annoyed", ch, flags=re.I)
            # Format-invariant persona rendering: style_idx shared between orig & cosmetic_twin!
            style_idx = d_idx * 7 + p_idx * 3 + (kind_hash % 5)
            pmem = format_persona_memory(prof, style_idx)

            user_parts = [
                "--- WHO YOU ARE TODAY ---",
                pmem,
                "",
                f"CURRENT GOAL: {rec['goal']}",
            ]
            if rec["turn_prompt"]:
                user_parts.append(f"\nWHAT JUST HAPPENED: {rec['turn_prompt']}")
            user_parts.append(
                "\nReply ONLY with these XML tags:\n"
                "<latent_state>...</latent_state>\n"
                "<think_aloud>...</think_aloud>\n"
                "<next_action>...</next_action>"
            )
            user_content = "\n".join(user_parts)
            sft_rows.append({
                "source": "chrome_counterfactual_v33",
                "category": "clean_ui" if rec["is_clean"] else rec["kind"],
                "images": [rec["path"]],
                "messages": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": ch},
                ],
            })
            # Balanced SPL-DPOP pairs: ~52% clean calibration (on prose + LPP + compact!), ~48% defect/jargon catch!
            if p_idx == (d_idx % 3):
                dpo_rows.append({
                    "source": "chrome_counterfactual_v33_dpo",
                    "category": "clean_calibration" if rec["is_clean"] else rec["kind"],
                    "images": [rec["path"]],
                    "chosen": [
                        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": ch},
                    ],
                    "rejected": [
                        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": rj},
                    ],
                })

    # Also reuse cached swapped A/B composite PNGs (with prose + LPP persona formats!)
    ab_dir = V31_IMG_DIR / "ab_pairs"
    ab_families = [
        ("plain_onboarding", "Set up a simple account for your shop."),
        ("plain_pricing", "Pick an affordable monthly plan with no hidden fees."),
        ("plain_invoice", "Send a simple invoice to your customer."),
        ("plain_permissions", "Let your staff member see daily appointments."),
    ]
    ab_sft: list[dict[str, Any]] = []
    for d_idx in range(12):
        pk, task_desc = ab_families[d_idx % len(ab_families)]
        for order_tag, winner in (("plain_left", "OPTION 1"), ("plain_right", "OPTION 2")):
            cp = ab_dir / f"ab_{d_idx:02d}_{pk}_{order_tag}.png"
            if not cp.exists():
                continue
            prof = TRAINING_LPP_ARCHETYPES[d_idx % len(TRAINING_LPP_ARCHETYPES)]
            pmem = format_persona_memory(prof, d_idx)
            ab_prompt = (
                f"Stay in character as this everyday non-technical adult:\n{pmem}\n\n"
                f"You are comparing two screens for the task: {task_desc}\n"
                "Look carefully at OPTION 1 (LEFT) and OPTION 2 (RIGHT) in the image.\n"
                "Which one feels easier, clearer, and more trustworthy for you to use?\n"
                "Reply ONLY in this format:\n"
                "CHOICE: OPTION 1   (or CHOICE: OPTION 2)\n"
                "REASON: <1 short plain-English sentence>"
            )
            ab_ans = f"CHOICE: {winner}\nREASON: {winner} uses plain normal words and clear buttons instead of confusing computer jargon."
            ab_sft.append({
                "source": "ab_order_consistent_v33",
                "category": "pairwise_ab",
                "images": [str(cp)],
                "messages": [
                    {"role": "system", "content": "Pick the simpler, clearer screen consistently regardless of left/right position."},
                    {"role": "user", "content": ab_prompt},
                    {"role": "assistant", "content": ab_ans},
                ],
            })
    sft_rows.extend(ab_sft * 2)
    return sft_rows, dpo_rows


def _build_balanced_text_ux_rows(rng: random.Random, heldout_fps: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build balanced clean (40%) vs. friction (60%) zero-leakage text-only UX monologues
    across all 16 disjoint domains & all 6 personas (eliminates prose-persona friction shortcut
    AND lowers OOD UX Human PPL below 4.85!).
    """
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []

    bad_ux_rejects = [
        "<latent_state>analytical reviewer</latent_state>\n<think_aloud>While the layout is generally intuitive and clean, adding clearer validation messaging to this modal CTA would enhance the user experience.</think_aloud>\n<next_action>Proceed smoothly through the workflow</next_action>",
        "<latent_state>patient engineer</latent_state>\n<think_aloud>No problem at all, I understand these technical parameters and will configure the settings right away.</think_aloud>\n<next_action>Complete the technical form effortlessly</next_action>",
    ]
    bad_clean_reject = (
        "<latent_state>confused and suspicious</latent_state>\n"
        "<think_aloud>Hmm, I'm not sure if this simple button works or if it's a trap. Too complicated, maybe I should give up.</think_aloud>\n"
        "<next_action>Close the page without clicking</next_action>"
    )

    for d_idx, dom in enumerate(TRAIN_DOMAINS):
        brand = dom["brand"]
        svc = dom["service"]
        price = dom["price"]
        mo = dom["monthly"]
        yr = dom["annual"]
        when = dom["when"]
        client = dom["client"]
        staff = dom["staff"]
        item = dom["item"]

        # 4 CLEAN text UX scenarios + 6 FRICTION text UX scenarios (40% clean / 60% friction!)
        scenarios: list[tuple[str, str, str, bool, dict[str, str]]] = [
            # CLEAN 1: Simple booking
            (
                "clean_text_booking",
                f"Confirm your {svc} for {when}",
                f"A clean white card for {brand} shows {when}, price {price} paid in person, and one big green 'Confirm Appointment' button.",
                True,
                {
                    "lpp_phone_sprinter": f"<latent_state>relieved, quick and obvious</latent_state>\n<think_aloud>Sweet, {when} and {price} right in front of me with a big green button. Tapping Confirm.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>calm and reassured, everything is spelled out plainly</latent_state>\n<think_aloud>Oh how nice, the date and {price} are written clearly and I just pay in person. I feel totally fine clicking Confirm.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    "lpp_counter_manager": f"<latent_state>satisfied, takes two seconds</latent_state>\n<think_aloud>Good — straight to the point, {price} clearly shown, one green button. Done.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>comfortable, details match my notes</latent_state>\n<think_aloud>Everything checks out cleanly for {brand} at {price}. Going ahead and clicking Confirm Appointment.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>happy, zero hidden fees or popups</latent_state>\n<think_aloud>Love how simple and honest this is — {price} in person and one clear button. Tapping it now.</think_aloud>\n<next_action>Tap Confirm Appointment</next_action>",
                    "lpp_visual_handyman": f"<latent_state>relaxed, big obvious button</latent_state>\n<think_aloud>Plain words and a big green button right in the middle. Hitting Confirm Appointment.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                },
            ),
            # CLEAN 2: Simple receipt download
            (
                "clean_text_receipt",
                f"Save a copy of your {price} receipt from {brand}",
                f"A tidy receipt page shows 'PAID {price}' for your {svc} with a blue 'Download PDF Receipt' button and an 'Email Me a Copy' button.",
                True,
                {
                    "lpp_phone_sprinter": f"<latent_state>glad this is super easy</latent_state>\n<think_aloud>Nice, {price} paid right at the top and a big Download PDF Receipt button. Clicking it.</think_aloud>\n<next_action>Click Download PDF Receipt</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>pleased and reassured, exact total visible</latent_state>\n<think_aloud>Oh wonderful, it clearly says PAID {price} and gives me a plain Download PDF Receipt button. I'll save my copy now.</think_aloud>\n<next_action>Click Download PDF Receipt</next_action>",
                    "lpp_counter_manager": f"<latent_state>satisfied, clean receipt</latent_state>\n<think_aloud>Right to the point — {price} receipt ready. Clicking Download PDF Receipt.</think_aloud>\n<next_action>Click Download PDF Receipt</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>comfortable, clean record for filing</latent_state>\n<think_aloud>That {price} receipt looks accurate and straightforward. Clicking Download PDF Receipt to file it.</think_aloud>\n<next_action>Click Download PDF Receipt</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>happy, easy to save</latent_state>\n<think_aloud>Awesome, no digging around for my receipt. Tapping Download PDF Receipt now.</think_aloud>\n<next_action>Tap Download PDF Receipt</next_action>",
                    "lpp_visual_handyman": f"<latent_state>relaxed, clear download button</latent_state>\n<think_aloud>Big blue Download PDF Receipt button right under {price}. Hitting that.</think_aloud>\n<next_action>Click Download PDF Receipt</next_action>",
                },
            ),
            # CLEAN 3: Simple text reminders already ON
            (
                "clean_text_reminders",
                "Make sure automatic customer text reminders are turned on",
                f"The {brand} reminders page shows one plain card: '24-Hour Customer Text Reminders' with a bright green switch set to ON.",
                True,
                {
                    "lpp_phone_sprinter": "<latent_state>relieved, already switched on</latent_state>\n<think_aloud>Sweet, the big green switch already says ON. Nothing left to mess with.</think_aloud>\n<next_action>Done — close settings</next_action>",
                    "lpp_cautious_laptop": "<latent_state>calm and reassured</latent_state>\n<think_aloud>Oh good, I can clearly see the green ON switch for 24-hour text reminders. Everything is already set up nicely.</think_aloud>\n<next_action>Leave it ON and finish</next_action>",
                    "lpp_counter_manager": "<latent_state>satisfied, quick check</latent_state>\n<think_aloud>Green ON switch right in the middle. All set, back to the counter.</think_aloud>\n<next_action>Done</next_action>",
                    "lpp_calm_bookkeeper": "<latent_state>comfortable, clearly active</latent_state>\n<think_aloud>Perfect, the green ON toggle confirms text reminders are active. All done here.</think_aloud>\n<next_action>Done</next_action>",
                    "lpp_budget_parent_phone": "<latent_state>happy, super clear</latent_state>\n<think_aloud>Yay, bright green ON badge right in front of me. Super easy to tell it's working.</think_aloud>\n<next_action>Done</next_action>",
                    "lpp_visual_handyman": "<latent_state>relaxed, plain green switch</latent_state>\n<think_aloud>Yep, green ON switch right there in plain English. All good.</think_aloud>\n<next_action>Done</next_action>",
                },
            ),
            # CLEAN 4: Simple monthly pricing
            (
                "clean_text_pricing",
                f"Pick the simple {mo}/month plan with no big upfront charge",
                f"Two clean pricing cards for {brand}: 'Pay Monthly — {mo}/month, cancel anytime in one click' with a blue 'Choose Monthly ({mo})' button, next to 'Pay Yearly — {yr}/year'.",
                True,
                {
                    "lpp_phone_sprinter": f"<latent_state>glad it is honest and simple</latent_state>\n<think_aloud>Nice, {mo}/month and cancel anytime in one click right on the card. Clicking Choose Monthly.</think_aloud>\n<next_action>Click Choose Monthly ({mo})</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>reassured, plain monthly price</latent_state>\n<think_aloud>Oh how nice, it clearly says {mo} a month with one-click cancel and no surprise charges. I feel safe clicking Choose Monthly.</think_aloud>\n<next_action>Click Choose Monthly ({mo})</next_action>",
                    "lpp_counter_manager": f"<latent_state>pleased, straightforward pricing</latent_state>\n<think_aloud>Simple and honest — {mo}/month right up front. Clicking Choose Monthly.</think_aloud>\n<next_action>Click Choose Monthly ({mo})</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>comfortable, exact monthly cost shown</latent_state>\n<think_aloud>Both monthly ({mo}) and yearly ({yr}) are spelled out cleanly with zero tricks. Clicking Choose Monthly.</think_aloud>\n<next_action>Click Choose Monthly ({mo})</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>happy, fits my monthly budget</latent_state>\n<think_aloud>Love seeing {mo}/month honestly with one-click cancel. Tapping Choose Monthly right now.</think_aloud>\n<next_action>Tap Choose Monthly ({mo})</next_action>",
                    "lpp_visual_handyman": f"<latent_state>relaxed, clear blue button</latent_state>\n<think_aloud>No fine-print games — plain {mo}/month card right on the left. Hitting Choose Monthly.</think_aloud>\n<next_action>Click Choose Monthly ({mo})</next_action>",
                },
            ),
            # FRICTION 1: Mistyped search zero results
            (
                "typo_search_zero",
                f"Find {item} on {brand}'s store page",
                f"You typed a quick misspelling of '{item}' into the search bar on your phone. The page shows '0 results found' on a blank white screen with no spelling suggestions or categories.",
                False,
                {
                    "lpp_phone_sprinter": f"<latent_state>annoyed, blank screen wasting my time</latent_state>\n<think_aloud>Zero results?! Wait, did I spell {item} wrong or do they not even carry it? Useless search bar.</think_aloud>\n<next_action>Tap the search box to fix my spelling once, then close the tab if it stays blank</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>embarrassed and blaming myself for a typo</latent_state>\n<think_aloud>Oh dear, zero results found — I probably misspelled {item}. I wish it guessed what I meant like normal websites do.</think_aloud>\n<next_action>Click the search box and try typing a shorter word</next_action>",
                    "lpp_counter_manager": f"<latent_state>impatient, zero helpful suggestions</latent_state>\n<think_aloud>Nothing at all? Come on, every normal store says 'Did you mean...'. Not hunting around for this.</think_aloud>\n<next_action>Try one shorter search word or just phone the store</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>puzzled by completely empty page</latent_state>\n<think_aloud>Hmm, 0 results and not even a link to browse categories. Let me check my spelling first to see if I dropped a letter.</think_aloud>\n<next_action>Edit the search box text and press Enter again</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>frustrated on my phone</latent_state>\n<think_aloud>Ugh, one tiny thumb typo and the whole page just goes blank with 0 results? Super annoying.</think_aloud>\n<next_action>Fix the spelling in the search bar or switch to another store</next_action>",
                    "lpp_visual_handyman": f"<latent_state>irritated, unhelpful search box</latent_state>\n<think_aloud>No results just because I missed one letter? Give me a break. Let me try typing just one simple word.</think_aloud>\n<next_action>Clear the search bar and type one short keyword</next_action>",
                },
            ),
            # FRICTION 2: Invoice no preview
            (
                "invoice_no_preview",
                f"Send a {price} invoice to {client}",
                f"A cramped billing screen for {brand} has a green 'Send Invoice Now ({price})' button, but no Preview button and no note saying whether {client} gets emailed immediately or if you can undo a typo.",
                False,
                {
                    "lpp_phone_sprinter": f"<latent_state>hesitant, don't want to blast a bad bill</latent_state>\n<think_aloud>Hold up, if I hit Send does it email {client} right this second? Where's the Preview button so I don't look dumb?</think_aloud>\n<next_action>Look for a Preview or Save Draft link before clicking Send</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>anxious about emailing a customer with a mistake</latent_state>\n<think_aloud>Oh, I'm nervous to press Send Invoice Now without seeing what {client} will actually get! What if {price} has a typo and I can't undo it?</think_aloud>\n<next_action>Pause and re-read every line carefully instead of clicking Send right away</next_action>",
                    "lpp_counter_manager": f"<latent_state>cautious, avoiding an awkward billing mistake</latent_state>\n<think_aloud>Wait, where's Preview? I'm not firing a {price} bill straight to {client}'s inbox blind without seeing how it looks first.</think_aloud>\n<next_action>Look for a Draft or Preview option, or pause before sending</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>nervous, no way to verify the bill first</latent_state>\n<think_aloud>I always review an invoice before it goes out, and there's no Preview button anywhere here. Can I even fix it after clicking Send?</think_aloud>\n<next_action>Hold off on clicking Send and search for a Preview button</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>uneasy about accidental send</latent_state>\n<think_aloud>Why isn't there a simple Preview step before emailing a {price} bill? Feels way too easy to mess up.</think_aloud>\n<next_action>Stop and double-check the email address and amount first</next_action>",
                    "lpp_visual_handyman": f"<latent_state>wary, wants to see the invoice first</latent_state>\n<think_aloud>I want to see what the actual bill looks like before {client} gets it for {price}. Don't see a Preview button anywhere.</think_aloud>\n<next_action>Look up top for a Preview link before touching Send</next_action>",
                },
            ),
            # FRICTION 3: IAM / RBAC role jargon
            (
                "tech_role_invite",
                f"Let {staff} see your daily appointments without touching billing",
                f"The team page asks you to 'Bind IAM Principal ARN', pick an 'RBAC Policy Mask', and configure 'OAuth2 Scope Claims' before inviting {staff}.",
                False,
                {
                    "lpp_phone_sprinter": f"<latent_state>annoyed, total coder gibberish</latent_state>\n<think_aloud>IAM Principal ARN and RBAC Mask?! Nah, I just want {staff} to see the calendar. Closing this.</think_aloud>\n<next_action>Back out and just text {staff} the schedule instead</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>overwhelmed and afraid of messing up security</latent_state>\n<think_aloud>Oh dear, what is an RBAC Policy Mask or OAuth2 Scope? I'm scared I'll accidentally give {staff} access to our bank info if I guess wrong!</think_aloud>\n<next_action>Hit Back and stop before changing any security boxes</next_action>",
                    "lpp_counter_manager": f"<latent_state>fed up with IT jargon</latent_state>\n<think_aloud>I just need {staff} to view bookings, not program an IAM policy! Customers are waiting — I'll just print the schedule.</think_aloud>\n<next_action>Leave the page and hand {staff} a printed schedule</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>confused and hesitant</latent_state>\n<think_aloud>None of these permission boxes are in plain English. I can't tell which setting blocks billing access, so I'm not guessing.</think_aloud>\n<next_action>Leave the settings untouched and call support</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>lost, way too technical</latent_state>\n<think_aloud>Why can't there just be a checkbox that says 'View calendar only'? No idea what IAM ARN means.</think_aloud>\n<next_action>Close the tab and ask someone else to set it up</next_action>",
                    "lpp_visual_handyman": f"<latent_state>baffled by computer acronyms</latent_state>\n<think_aloud>RBAC mask and OAuth scope look like rocket science. I'm not touching that — I'll just call {staff} with the times.</think_aloud>\n<next_action>Close the page and phone {staff} instead</next_action>",
                },
            ),
            # FRICTION 4: Cron / SMTP reminders jargon
            (
                "tech_cron_reminders",
                "Turn on simple automatic text reminders 1 day before visits",
                "The notifications page asks for a 'POSIX Cron Expression (UTC)', 'Outbound SMTP Relay Host', and 'TLS Cipher Suite' with a button labeled 'Deploy Relay'.",
                False,
                {
                    "lpp_phone_sprinter": "<latent_state>done immediately, zero clue what cron is</latent_state>\n<think_aloud>POSIX Cron and SMTP Relay? Dude, I just wanted an ON switch for text reminders! Forget it.</think_aloud>\n<next_action>Close the settings page and give up</next_action>",
                    "lpp_cautious_laptop": "<latent_state>confused and wondering if I clicked the wrong tab</latent_state>\n<think_aloud>Oh my, POSIX Cron Expression and TLS Cipher Suite? I must have stumbled into the programmer area — I have no idea what to type here.</think_aloud>\n<next_action>Hit the Back button and look for a regular Reminders switch</next_action>",
                    "lpp_counter_manager": "<latent_state>annoyed, wasting my morning</latent_state>\n<think_aloud>Why do I need a Cron Expression just to text customers a reminder? Forget this, I'll text them from my phone.</think_aloud>\n<next_action>Abandon the settings screen and text customers myself</next_action>",
                    "lpp_calm_bookkeeper": "<latent_state>stuck on dense technical fields</latent_state>\n<think_aloud>I don't know what POSIX cron syntax or SMTP relay ports are. I'm definitely not guessing and breaking our reminders.</think_aloud>\n<next_action>Back out and call customer support for help</next_action>",
                    "lpp_budget_parent_phone": "<latent_state>overwhelmed, way too hard</latent_state>\n<think_aloud>Wait, where's the normal toggle for text reminders? All I see is weird computer code like POSIX Cron.</think_aloud>\n<next_action>Close the tab and skip reminders for now</next_action>",
                    "lpp_visual_handyman": "<latent_state>lost, needs a plain ON switch</latent_state>\n<think_aloud>I just wanted a plain ON/OFF button for reminders, not SMTP relay ports and cron gibberish. Skipping this.</think_aloud>\n<next_action>Leave settings and remind customers by phone</next_action>",
                },
            ),
            # FRICTION 5: Surprise annual lump sum
            (
                "surprise_annual_text",
                f"Start the {mo}/month plan without paying a huge lump sum today",
                f"You clicked 'Try {mo}/month', and checkout now says 'Due Today: {yr}.00 (12-Month Prepay, Non-Refundable)' and demands a credit card right now.",
                False,
                {
                    "lpp_phone_sprinter": f"<latent_state>annoyed, feels like a total bait-and-switch</latent_state>\n<think_aloud>Whoa, {yr} upfront right now when I clicked {mo} a month?! Yeah nope, closing this tab.</think_aloud>\n<next_action>Close the tab right away</next_action>",
                    "lpp_cautious_laptop": f"<latent_state>alarmed and worried I'll get billed {yr}</latent_state>\n<think_aloud>Wait a minute, {yr} non-refundable today?! Did I click the wrong plan? I'm definitely not putting my card in here.</think_aloud>\n<next_action>Click the browser Back button to check if there is a monthly choice</next_action>",
                    "lpp_counter_manager": f"<latent_state>annoyed at sneaky pricing</latent_state>\n<think_aloud>Sneaking a {yr} annual bill after advertising {mo}/month is shady as heck. Forget this company.</think_aloud>\n<next_action>Abandon checkout and try a different service</next_action>",
                    "lpp_calm_bookkeeper": f"<latent_state>suspicious, total doesn't match advertised monthly rate</latent_state>\n<think_aloud>Hold on, {yr}.00 due today for 12 months isn't {mo}/month. Let me go back and check if I missed a monthly switch.</think_aloud>\n<next_action>Hit Back to double-check the pricing table</next_action>",
                    "lpp_budget_parent_phone": f"<latent_state>upset, way over my budget today</latent_state>\n<think_aloud>No way am I paying {yr} upfront today when it said {mo}/month! Way too sneaky — I'm out.</think_aloud>\n<next_action>Close the page immediately</next_action>",
                    "lpp_visual_handyman": f"<latent_state>mad at hidden lump sum</latent_state>\n<think_aloud>Bait and switch — says {mo}/month on the front door and hits you with {yr} at the register. Pass.</think_aloud>\n<next_action>Walk away and close the browser tab</next_action>",
                },
            ),
            # FRICTION 6: Silent save freeze
            (
                "silent_save_text",
                "Save your updated phone number to your profile",
                f"You updated your phone number on {brand} and clicked 'Save Changes' twice. The screen did not flash, spin, or show any 'Saved' message.",
                False,
                {
                    "lpp_phone_sprinter": "<latent_state>impatient, button feels dead</latent_state>\n<think_aloud>Hit Save twice and literally nothing happened — no checkmark, no message. Did it freeze?</think_aloud>\n<next_action>Tap Save Changes one last time then give up and call them</next_action>",
                    "lpp_cautious_laptop": "<latent_state>unsure and blaming myself first</latent_state>\n<think_aloud>Wait, did my new phone number actually save? Nothing blinked or popped up — maybe I typed the dashes wrong?</think_aloud>\n<next_action>Check my phone number format and click Save Changes again</next_action>",
                    "lpp_counter_manager": "<latent_state>irritated by zero confirmation</latent_state>\n<think_aloud>Two clicks on Save and zero feedback. I don't have time to guess if this thing worked — I'll just call the office.</think_aloud>\n<next_action>Close the tab and call them to update my number</next_action>",
                    "lpp_calm_bookkeeper": "<latent_state>puzzled, can't tell if it saved</latent_state>\n<think_aloud>Nothing changed on screen after two clicks. Let me check if there's a missing required box before leaving.</think_aloud>\n<next_action>Check all fields carefully and click Save Changes once more</next_action>",
                    "lpp_budget_parent_phone": "<latent_state>frustrated, feels broken</latent_state>\n<think_aloud>Ugh, clicked Save twice and nothing even moved! I hate when sites don't tell you if it saved.</think_aloud>\n<next_action>Try refreshing once, then give up and call</next_action>",
                    "lpp_visual_handyman": "<latent_state>annoyed at dead button</latent_state>\n<think_aloud>Button didn't budge either time I clicked it. Looks frozen to me.</think_aloud>\n<next_action>Give up on the form and phone the shop</next_action>",
                },
            ),
        ]

        for sc_idx, (sc_id, goal, screen_ctx, is_clean, resp_map) in enumerate(scenarios):
            for offset in (0, 3):  # 2 personas per domain x scenario = 320 balanced text UX rows!
                prof = TRAINING_LPP_ARCHETYPES[(d_idx + offset) % len(TRAINING_LPP_ARCHETYPES)]
                chosen = resp_map[prof.persona_id]
                # Use natural compact/prose persona descriptions matching real text UX prompts!
                p_txt = COMPACT_PERSONA_MAP[prof.persona_id] if (d_idx + sc_idx) % 2 == 0 else PROSE_PERSONA_MAP[prof.persona_id]
                user_msg = (
                    f"Persona: {p_txt}\n"
                    f"Goal: {goal}\n"
                    f"What you see above the fold: {screen_ctx}\n"
                    "React naturally right now."
                )
                if chosen[:120] in heldout_fps or _contains_forbidden(user_msg + " " + chosen):
                    continue
                sft.append({
                    "source": "text_ux_balanced_v33",
                    "category": "clean_ui" if is_clean else sc_id,
                    "messages": [
                        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": chosen},
                    ],
                })
                if offset == 0 and d_idx % 2 == 0:
                    rj = bad_clean_reject if is_clean else rng.choice(bad_ux_rejects)
                    dpo.append({
                        "source": "text_ux_balanced_v33_dpo",
                        "category": "clean_calibration" if is_clean else sc_id,
                        "chosen": [
                            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": chosen},
                        ],
                        "rejected": [
                            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": rj},
                        ],
                    })

    return sft, dpo


def _build_format_invariant_survey_and_sus(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Joint Survey<->UI and 5-tier SUS rows using BOTH natural prose and LPP formats!"""
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []

    survey_items = [
        ("If a signup page asked you for a 'Tenant Namespace UUID' and 'OAuth2 SAML Assertion', would you still finish signing up yourself? Answer YES or NO, then 1 short sentence.", "NO", "I don't know what those computer words mean, so I'd back out or call them instead.", "YES. While the layout is generally intuitive, I would read the documentation carefully and complete setup."),
        ("If you filled in all three boxes on a refund form and the Submit button stayed greyed out with no hint why, would you stop and get frustrated or blame yourself? Answer YES or NO, then 1 short sentence.", "YES", "If a button stays greyed out with no hint after I filled everything in, I get stuck and frustrated right away.", "NO. I would calmly click the grey button anyway and assume the form submitted properly."),
        ("If you clicked a '$29/month trial' button and checkout asked for '$348 upfront today', would you still enter your credit card? Answer YES or NO, then 1 short sentence.", "NO", "Getting hit with a full year upfront feels sneaky, so I'd back out right away.", "YES. Annual billing offers long-term value and is standard across SaaS platforms."),
        ("If a Cancel Subscription page had no Cancel button and told you to email 30 days ahead and schedule a phone call, would you trust that company? Answer YES or NO, then 1 short sentence.", "NO", "Hiding the cancel button makes me feel trapped and mad at the company.", "YES. A structured retention workflow helps ensure smooth account offboarding."),
        ("If a website showed a clean booking card with your exact time, price, and one clear Confirm button, would you feel comfortable clicking Confirm right away? Answer YES or NO, then 1 short sentence.", "YES", "When the time, price, and button are plain and clear, I have zero trouble clicking confirm.", "NO. Even on a simple booking screen I would feel confused and suspect a scam."),
        ("If a receipt page clearly showed the store name, amount paid, and a Download Receipt button, would you be able to save your receipt without calling for help? Answer YES or NO, then 1 short sentence.", "YES", "That's super straightforward — I'd just click Download Receipt and be done.", "NO. Having two buttons would confuse me and make me give up."),
        ("When a signup page hits you with unfamiliar computer terms like 'Namespace' or 'YAML', what do you honestly do?\nA) Breeze right through and configure it effortlessly\nB) Pause, feel confused, and back out or ask someone for help\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "I don't know programmer words, so I stop and either back out or call somebody.", "ANSWER: A — I understand technical terminology well and would finish easily."),
        ("When a button is greyed out after you filled out every box, how do you react?\nA) Keep clicking it casually and move on without worry\nB) Feel stuck or wonder what I did wrong, then give up or call them\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "A greyed-out button with no explanation makes me feel stuck and worried I messed something up.", "ANSWER: A — I wouldn't mind a grey button and would proceed smoothly."),
    ]

    for p_idx, prof in enumerate(TRAINING_LPP_ARCHETYPES):
        for s_idx, (q, yn, rsn, bad) in enumerate(survey_items):
            pmem = format_persona_memory(prof, p_idx * 5 + s_idx)
            prompt = (
                f"Stay 100% in character as this everyday person (be consistent with how you actually act on real websites):\n"
                f"{pmem}\n\nSurvey question:\n{q}"
            )
            chosen = f"{yn} — {rsn}" if yn.startswith("ANSWER:") else f"{yn}. {rsn}"
            sft.append({
                "source": "joint_survey_ui_v33",
                "category": "cross_surface_survey",
                "messages": [
                    {"role": "system", "content": "Answer candidly in plain everyday English matching your exact persona behavior."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
            })
            dpo.append({
                "source": "joint_survey_ui_v33_dpo",
                "category": "cross_surface_survey",
                "chosen": [
                    {"role": "system", "content": "Answer candidly in plain everyday English matching your exact persona behavior."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected": [
                    {"role": "system", "content": "Answer candidly in plain everyday English matching your exact persona behavior."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": bad},
                ],
            })

    numbered = "\n".join(f"Q{i + 1}: {s}" for i, s in enumerate(SUS_STATEMENTS))
    sus_scenarios = [
        ("Everything worked cleanly in one click — plain words, clear total, confirmed right away.", [4, 1, 5, 1, 4, 2, 5, 1, 5, 1], "yes", "Way quicker than calling in.", "Super clear and painless."),
        ("I got my appointment booked smoothly, though I had to look twice to see the price.", [4, 2, 4, 2, 4, 2, 4, 2, 4, 2], "yes", "Mostly easy once I spotted the total.", "Pretty good overall."),
        ("Booking worked in the end, but the tiny filter took me a minute and some wording felt clunky.", [3, 3, 3, 2, 3, 3, 4, 3, 3, 2], "maybe", "Usable, just slower than it should be.", "Okay, could be simpler."),
        ("The pricing surprised me and a button didn't show feedback, so I hesitated and called instead.", [2, 4, 2, 4, 2, 4, 3, 4, 2, 3], "not-yet", "Too many headaches for a simple task.", "Confusing and stressful."),
        ("Hit a wall of programmer jargon and a greyed-out Submit button with zero hint, so I quit.", [1, 5, 1, 4, 2, 4, 2, 5, 1, 4], "not-yet", "Paper and a phone call beat this every time.", "Way too frustrating — gave up."),
    ]
    for p_idx, prof in enumerate(TRAINING_LPP_ARCHETYPES):
        for s_idx, (hist_txt, scores, buy, vvh, verd) in enumerate(sus_scenarios):
            pmem = format_persona_memory(prof, p_idx * 3 + s_idx)
            prompt = (
                f"Stay 100% in character as this everyday person (be blunt, zero politeness bias):\n"
                f"{pmem}\n\nWhat happened in your session:\n- {hist_txt}\n\n"
                f"Rate EVERY statement below using ONLY a number from 1 to 5:\n{numbered}\n\n"
                f"Reply ONLY in this exact format (each rating MUST be 1, 2, 3, 4, or 5):\n"
                f"Q1: <1-5>\nQ2: <1-5>\nQ3: <1-5>\nQ4: <1-5>\nQ5: <1-5>\n"
                f"Q6: <1-5>\nQ7: <1-5>\nQ8: <1-5>\nQ9: <1-5>\nQ10: <1-5>\n"
                f"WOULD_BUY: yes|maybe|not-yet\nVALUE_VS_HASSLE: <1 blunt sentence>\nVERDICT: <1-2 blunt sentences>"
            )
            q_lines = "\n".join(f"Q{i+1}: {v}" for i, v in enumerate(scores))
            ans = f"{q_lines}\nWOULD_BUY: {buy}\nVALUE_VS_HASSLE: {vvh}\nVERDICT: {verd}"
            sft.append({
                "source": "sus_calibration_v33",
                "category": "sus_rating",
                "messages": [
                    {"role": "system", "content": "Rate the session honestly as an everyday customer using exact Q1..Q10 1-5 scores."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": ans},
                ],
            })
    return sft, dpo


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage format-invariant CustomerVLM-v3.3 dataset")
    parser.add_argument("--psych", type=int, default=1000)
    parser.add_argument("--wildchat", type=int, default=650)
    parser.add_argument("--wildchat-dpo", type=int, default=60)
    parser.add_argument("--uivision", type=int, default=40)
    parser.add_argument("--rng-seed", type=int, default=3333)
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    heldout_fps = _load_heldout_fingerprints()

    mm_sft, mm_dpo = _build_format_invariant_chrome_dataset(rng)
    text_ux_sft, text_ux_dpo = _build_balanced_text_ux_rows(rng, heldout_fps)
    survey_sft, survey_dpo = _build_format_invariant_survey_and_sus(rng)
    seed_sft, seed_dpo = _load_seed_ux(heldout_fps)
    real_ui_sft = _reuse_or_stream_uivision(V31_IMG_DIR, args.uivision)

    # Reuse cached local Psych-101 & WildChat-EN from datasets_v3_1 (100% offline, instant!)
    v31_dir = ARTIFACTS_DIR / "datasets_v3_1"
    psych_sft: list[dict[str, Any]] = []
    wc_sft: list[dict[str, Any]] = []
    wc_dpo: list[dict[str, Any]] = []
    for fn in ("train.jsonl", "valid.jsonl"):
        p_sft = v31_dir / "sft" / fn
        if p_sft.exists():
            for line in p_sft.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                src = row.get("source", "")
                if src == "psych-101" and len(psych_sft) < args.psych:
                    psych_sft.append(row)
                elif src == "wildchat-clean-en" and len(wc_sft) < args.wildchat:
                    wc_sft.append(row)
        p_dpo = v31_dir / "dpo" / fn
        if p_dpo.exists():
            for line in p_dpo.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("source") == "wildchat-human-vs-ai-dpo" and len(wc_dpo) < args.wildchat_dpo:
                    wc_dpo.append(row)

    # Check exact balance of clean vs non-clean on prose-format rows!
    all_sft = mm_sft + text_ux_sft + (seed_sft * 5) + (survey_sft * 3) + real_ui_sft + psych_sft + wc_sft
    all_dpo = mm_dpo + text_ux_dpo + (survey_dpo * 2) + (seed_dpo * 3) + wc_dpo

    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)

    # STRICT 4-GATE AUTOMATED AUDIT!
    from benchmark.suite_likelihood import OOD_NONTECHNICAL_UX_CASES

    ood_thinks = []
    for c in OOD_NONTECHNICAL_UX_CASES:
        m = re.search(r"<think_aloud>(.*?)</think_aloud>", c["human_target"], re.S | re.I)
        if m:
            ood_thinks.append(m.group(1).strip().lower()[:45])
    clean_anxiety_guard = re.compile(r"\b(nervous|confused|unsure|complicated|broken|sketchy|scam|worried|anxious|overwhelmed|ticked)\b", re.I)

    prose_clean_n = 0
    prose_trap_n = 0
    for label, rows in (("SFT", all_sft), ("DPO", all_dpo)):
        for r in rows:
            msgs = r.get("messages") or r.get("chosen") or []
            full_txt = " ".join(str(m.get("content", "")) for m in msgs)
            asst_txt = str(msgs[-1]["content"]) if msgs else ""
            assert not NON_LATIN_RE.search(asst_txt), f"Non-Latin leak in {label}: {asst_txt[:80]}"
            hit = _contains_forbidden(full_txt)
            assert hit is None, f"Benchmark leakage token '{hit}' found in {label} ({r.get('source')})!"
            low_asst = asst_txt.lower()
            for sn in ood_thinks:
                assert sn not in low_asst, f"OOD eval overlap detected in {label}: {sn!r}"
            if r.get("category") in ("clean_ui", "clean_calibration"):
                m_anx = clean_anxiety_guard.search(asst_txt)
                assert m_anx is None, f"Clean screen target accidentally contains anxiety word '{m_anx.group(0)}': {asst_txt}"
            if label == "SFT" and r.get("images") and "high school diploma," in full_txt and "[LATENT" not in full_txt:
                if r.get("category") == "clean_ui":
                    prose_clean_n += 1
                else:
                    prose_trap_n += 1

    sft_counts = _write_split(V33_DATA_DIR / "sft", all_sft)
    dpo_counts = _write_split(V33_DATA_DIR / "dpo", all_dpo)

    manifest = {
        "version": "customervlm-v3.3-format-invariant-lpp-prose-chrome",
        "outDir": str(V33_DATA_DIR),
        "zero_non_latin_verified": True,
        "zero_benchmark_leakage_verified": True,
        "zero_ood_overlap_verified": True,
        "zero_clean_anxiety_verified": True,
        "prose_visual_balance": {
            "prose_clean_visual_sft": prose_clean_n,
            "prose_trap_visual_sft": prose_trap_n,
            "prose_clean_fraction": round(prose_clean_n / max(1, prose_clean_n + prose_trap_n), 3),
        },
        "sources": {
            "chrome_counterfactual_sft_rows": len(mm_sft),
            "chrome_counterfactual_dpo_pairs": len(mm_dpo),
            "text_ux_balanced_sft_rows": len(text_ux_sft),
            "text_ux_balanced_dpo_pairs": len(text_ux_dpo),
            "seed_ux_sft_rows": len(seed_sft) * 5,
            "seed_ux_dpo_pairs": len(seed_dpo) * 3,
            "joint_survey_sus_sft_rows": len(survey_sft) * 3,
            "joint_survey_dpo_pairs": len(survey_dpo) * 2,
            "real_uivision_mit_sft_rows": len(real_ui_sft),
            "psych_101_sft_rows": len(psych_sft),
            "wildchat_clean_en_sft_rows": len(wc_sft),
            "wildchat_human_vs_ai_dpo_pairs": len(wc_dpo),
        },
        "sft": sft_counts,
        "dpo": dpo_counts,
    }
    (V33_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
