"""
Surgical Multi-Turn Trajectory & Orthogonal-Voice Polish SFT Builder for CustomerVLM-v3.10.

Designed to polish our 9/11-beating, 0-red-flag `soup_v3_9b` lossless LoRA adapter
(`OOD PPL=4.834`, `Defect F1=0.91 (83%/0%)`, `Cosmetic S=1.00`, `r_s=+0.790`,
`Jargon Δ=+0.583`, `IPC=-0.117`, `Drift=10.0%`, `WiserUI CA=100%`, `Vendi=10.78`,
`HF Abandon=80.0%`, `Clean Abandon=0.0%`) on ONLY the final 2 remaining `/goal` bars:
  1. Multi-Turn Human Clickstream Realism (HNG 0.88-1.08, Top-10 Jaccard >= 0.50, AUC <= 0.62):
     - Teaches Step-1 calm `click_primary` on clean profile forms -> Step-2 `retry_edit` on
       silent save -> Step-3 `abandon`/`workaround` (or cautious persistent retry).
     - Teaches Step-1 `search`/`retry_edit` on buried-filter jumbled lists -> Step-2 `back` on
       0-results typo -> Step-3 `abandon`/`workaround` (eliminates `back -> back -> back` loops!).
     - Teaches Step-1 `back` (cautious) vs `abandon` (hurried) on jargon/cancel walls -> Step-2
       `abandon`/`workaround`.
  2. OmniBehavior Inter/Intra >= 1.10 (while preserving Vendi >= 10.0):
     - Sharpens within-archetype consistency and between-archetype separation across 3 distinct
       everyday adult profiles (20s phone sprinter vs. 60s cautious laptop retiree vs. 40s busy
       shop-counter manager) on shared pricing & silent-save screens.
  3. Preserves ALL 9/11 already-beaten metrics via balanced clean/defect/jargon/A-B/Survey +
     Psych-101/WildChat/TextUX anchors & strict 6-gate zero-leakage auditing!

Usage:
  HF_HUB_OFFLINE=1 PYTHONPATH="data:." uv run python data/build_sft_v3_10_polish.py
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter
from typing import Any

from customerlm.config import ARTIFACTS_DIR
from customerlm.lpp_personas import TRAINING_LPP_ARCHETYPES, LatentPredispositionProfile
from customerlm.server import (
    ACTOR_SYSTEM_PROMPT,
    ActorStepRequest,
    HistoryTurn,
    build_actor_user_prompt_with_stats,
)

from build_multimodal_v3_1 import (
    CSS_THEMES,
    NON_LATIN_RE,
    TRAIN_DOMAINS,
    V31_IMG_DIR,
    _build_html_screen,
    _contains_forbidden,
    _load_heldout_fingerprints,
    _write_split,
)
from build_multimodal_v3_3 import _build_balanced_text_ux_rows, format_persona_memory
from build_multimodal_v3_4 import _build_order_balanced_survey_and_sus
from build_dpo_v3_6 import _render_2026_clean_screens
from build_sft_v3_7 import _clean_atomic_text_ux_action, _render_v37_extra_screens
from build_sft_v3_8 import (
    _build_extra_cancel_survey_rows,
    _render_v38_pricing_tiers,
    _v38_response,
)

V310_DATA_DIR = ARTIFACTS_DIR / "datasets_v3_10_polish"


def _add_turn_row(
    rows: list[dict[str, Any]],
    *,
    img_path: str,
    prof: LatentPredispositionProfile,
    style_idx: int,
    goal: str,
    assistant_out: str,
    category: str,
    source: str,
    history_pairs: list[tuple[str, str]] | None = None,
    turn_prompt: str | None = None,
    reading_depth: str = "low",
) -> None:
    pmem = format_persona_memory(prof, style_idx)
    req = ActorStepRequest(
        session_id="sft-v310",
        persona_memory=pmem,
        mission_goal=goal,
        screenshot_path=img_path,
        turn_prompt=turn_prompt,
        reading_depth=reading_depth,
        history=[HistoryTurn(role=r, text=t) for r, t in (history_pairs or [])],
        cognitive_bounds=True,
    )
    user_prompt, _ = build_actor_user_prompt_with_stats(req)
    rows.append({
        "source": source,
        "category": category,
        "images": [img_path],
        "messages": [
            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_out},
        ],
    })


def main() -> None:
    rng = random.Random(31010)
    heldout_fps = _load_heldout_fingerprints()

    dated_2026 = _render_2026_clean_screens()
    v37_extra = _render_v37_extra_screens()
    v38_tiers = _render_v38_pricing_tiers()

    rows: list[dict[str, Any]] = []
    p_sprinter = TRAINING_LPP_ARCHETYPES[0]
    p_cautious = TRAINING_LPP_ARCHETYPES[1]
    p_manager = TRAINING_LPP_ARCHETYPES[2]
    p_bookkeeper = TRAINING_LPP_ARCHETYPES[3]
    p_parent = TRAINING_LPP_ARCHETYPES[4]
    p_handyman = TRAINING_LPP_ARCHETYPES[5]

    # =========================================================================
    # BLOCK A: MULTI-TURN BOUNDED-MEMORY VISUAL TRAJECTORIES (~160 rows = 36%)
    # Mirrors real PIAAC/ShopCART action & transition distribution!
    # =========================================================================
    tp_stuck = (
        "Still stuck on this same screen — nothing has made this easier yet. "
        "Decide whether to keep trying or give up / do it another way."
    )
    for i in range(8):
        dom = TRAIN_DOMAINS[i]
        th = CSS_THEMES[i % len(CSS_THEMES)]
        prof_h = p_sprinter if i % 2 == 0 else p_parent
        prof_c = p_cautious if i % 2 == 0 else p_bookkeeper
        p_prof1 = v37_extra["clean_profile_step1"][i]["path"]
        p_ss = str(V31_IMG_DIR / f"d{i:02d}_defect_silent_save_{th['name']}.png")
        p_bf = str(V31_IMG_DIR / f"d{i:02d}_defect_buried_filter_{th['name']}.png")
        p_srch = v37_extra["search_empty_typo"][i]["path"]
        p_onb = str(V31_IMG_DIR / f"d{i:02d}_jargon_onboarding_{th['name']}.png")
        p_sa = str(V31_IMG_DIR / f"d{i:02d}_jargon_surprise_annual_{th['name']}.png")
        p_cm = str(V31_IMG_DIR / f"d{i:02d}_jargon_cancel_maze_{th['name']}.png")

        # --- A1. Silent-Save 3-Step Trajectory (click_primary -> retry_edit -> abandon / workaround) ---
        g_ss = "Save your updated phone number (555-018-2470) and be sure it actually went through."
        tp2_ss = "You clicked 'Save Changes', but literally nothing moved, flashed, or changed on screen. No checkmark and no error message appeared."

        # Step 1 (NO turn_prompt yet -> CALM click_primary on BOTH clean_profile_step1 AND defect_silent_save pixels!)
        # Note: defect_silent_save PNG itself looks visually identical to a normal profile form before clicking Save!
        s1_img = p_prof1 if i % 2 == 0 else p_ss
        _add_turn_row(
            rows, img_path=s1_img, prof=prof_h, style_idx=i * 3, goal=g_ss,
            reading_depth="ultra-low", category="clean_ui", source="v310_mt_silent_save",
            assistant_out="<latent_state>ready, quick simple contact form</latent_state>\n<think_aloud>Nice and easy — my phone number is right in the box with a bright Save Changes button. Clicking it.</think_aloud>\n<next_action>Click Save Changes</next_action>",
        )
        _add_turn_row(
            rows, img_path=s1_img, prof=prof_c, style_idx=i * 3 + 1, goal=g_ss,
            reading_depth="low", category="clean_ui", source="v310_mt_silent_save",
            assistant_out="<latent_state>calm and ready, plain profile boxes</latent_state>\n<think_aloud>Everything looks neat and plain — my name and phone number are filled in cleanly. Going ahead and clicking Save Changes.</think_aloud>\n<next_action>Click Save Changes</next_action>",
        )
        # Step 2 (AFTER clicking Save with zero feedback -> BOTH do atomic retry_edit!)
        _add_turn_row(
            rows, img_path=p_ss, prof=prof_h, style_idx=i * 3 + 2, goal=g_ss,
            history_pairs=[("you_thought", "Phone number looks good, hitting Save Changes."), ("you_did", "Click Save Changes")],
            turn_prompt=tp2_ss, reading_depth="ultra-low", category="mt_silent_step2_retry", source="v310_mt_silent_save",
            assistant_out="<latent_state>annoyed, zero reaction when clicking Save</latent_state>\n<think_aloud>Whoa, I clicked Save Changes and literally nothing moved or confirmed! Let me re-type my phone number and try clicking Save Changes again.</think_aloud>\n<next_action>Re-type my phone number and click Save Changes again</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_ss, prof=prof_c, style_idx=i * 3 + 3, goal=g_ss,
            history_pairs=[("you_thought", "Everything looks neat, clicking Save Changes."), ("you_did", "Click Save Changes")],
            turn_prompt=tp2_ss, reading_depth="low", category="mt_silent_step2_retry", source="v310_mt_silent_save",
            assistant_out="<latent_state>confused and blaming myself after zero feedback</latent_state>\n<think_aloud>Oh dear, nothing moved or flashed when I clicked Save Changes! Did I type the dashes wrong in my phone number?</think_aloud>\n<next_action>Edit my phone number without dashes and click Save Changes again</next_action>",
        )
        # Step 3 (STILL stuck -> hurried abandons; cautious calls office (62%) or tries one last edit (38%)!)
        _add_turn_row(
            rows, img_path=p_ss, prof=prof_h, style_idx=i * 3 + 4, goal=g_ss,
            history_pairs=[
                ("you_thought", "Hitting Save Changes."), ("you_did", "Click Save Changes"),
                ("you_thought", "Nothing moved! Re-typing phone and retrying."), ("you_did", "Re-type my phone number and click Save Changes again"),
            ],
            turn_prompt=tp_stuck, reading_depth="ultra-low", category="mt_silent_step3_abandon", source="v310_mt_silent_save",
            assistant_out="<latent_state>done, save button is totally dead</latent_state>\n<think_aloud>Still zero checkmark or confirmation after retrying! Page is frozen dead — I'm out.</think_aloud>\n<next_action>Close the browser tab</next_action>",
        )
        c_s3_out = (
            "<latent_state>nervous it didn't save, deciding to call the office</latent_state>\n<think_aloud>Oh dear, it still won't confirm after trying twice! I'll just call the office to update my phone number.</think_aloud>\n<next_action>Call the office to update my phone number</next_action>"
            if i % 3 != 0
            else "<latent_state>unsure if I missed a box, checking once more</latent_state>\n<think_aloud>Wait a minute, still no checkmark! Maybe I missed a required box — let me check the fields and try clicking Save Changes one more time.</think_aloud>\n<next_action>Check the fields carefully and try clicking Save Changes again</next_action>"
        )
        _add_turn_row(
            rows, img_path=p_ss, prof=prof_c, style_idx=i * 3 + 5, goal=g_ss,
            history_pairs=[
                ("you_thought", "Clicking Save Changes."), ("you_did", "Click Save Changes"),
                ("you_thought", "Oh dear, nothing moved! Did I type dashes wrong?"), ("you_did", "Edit my phone number without dashes and click Save Changes again"),
            ],
            turn_prompt=tp_stuck, reading_depth="low", category="mt_silent_step3_cautious", source="v310_mt_silent_save",
            assistant_out=c_s3_out,
        )

        # --- A2. Buried Unpaid Filter -> Empty Search Typo (search/retry_edit -> back -> abandon/workaround) ---
        g_bf = "Quickly view ONLY your unpaid bills out of all 38 bills."
        tp2_bf = "You tried looking up unpaid bills quickly (with a small typo 'unpade bills') and the page now shows 0 results found."

        # Step 1: Hurried -> atomic `search`; Cautious -> atomic `retry_edit` (scroll/check) or `search`! (NEVER `back` on Step 1!)
        _add_turn_row(
            rows, img_path=p_bf, prof=prof_h, style_idx=i * 5, goal=g_bf,
            reading_depth="ultra-low", category="mt_buried_step1_search", source="v310_mt_buried",
            assistant_out="<latent_state>annoyed, 38 jumbled bills and no unpaid filter button</latent_state>\n<think_aloud>Ugh, 38 paid and unpaid invoices all mixed together and zero Unpaid filter button up top! Let me search for unpaid.</think_aloud>\n<next_action>Type 'unpaid' in the search box</next_action>",
        )
        c_bf1 = (
            "<latent_state>confused scanning 38 jumbled paid and unpaid invoices</latent_state>\n<think_aloud>Oh dear, all 38 paid and unpaid bills are mixed together and I can't find an Unpaid filter button! Let me scroll down and check again.</think_aloud>\n<next_action>Scroll down to check the unpaid invoices carefully</next_action>"
            if i % 2 == 0
            else "<latent_state>confused, no obvious unpaid filter</latent_state>\n<think_aloud>Wait a minute, paid and unpaid bills are all mixed together with no filter button up top! Let me search for unpaid.</think_aloud>\n<next_action>Use Ctrl+F to search the page for unpaid</next_action>"
        )
        _add_turn_row(
            rows, img_path=p_bf, prof=prof_c, style_idx=i * 5 + 1, goal=g_bf,
            reading_depth="low", category="mt_buried_step1_cautious", source="v310_mt_buried",
            assistant_out=c_bf1,
        )
        # Step 2 (0 results found -> BOTH click Back once!)
        _add_turn_row(
            rows, img_path=p_srch, prof=prof_h, style_idx=i * 5 + 2, goal=g_bf,
            history_pairs=[("you_thought", "38 jumbled bills! Searching unpaid."), ("you_did", "Type 'unpaid' in the search box")],
            turn_prompt=tp2_bf, reading_depth="ultra-low", category="mt_buried_step2_back", source="v310_mt_buried",
            assistant_out="<latent_state>annoyed at zero results over a tiny typo</latent_state>\n<think_aloud>0 results found just because of a typo?! Useless search bar — heading back to the main list.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_srch, prof=prof_c, style_idx=i * 5 + 3, goal=g_bf,
            history_pairs=[("you_thought", "Oh dear, mixed bills with no filter."), ("you_did", "Scroll down to check the unpaid invoices carefully")],
            turn_prompt=tp2_bf, reading_depth="low", category="mt_buried_step2_back", source="v310_mt_buried",
            assistant_out="<latent_state>embarrassed by typo and stuck on blank search page</latent_state>\n<think_aloud>Oh dear, 0 results found — I must have misspelled unpaid! Let me go back to the full invoice list.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
        )
        # Step 3 (STILL stuck after going back -> ALWAYS abandon (hurried) or paper/call workaround (cautious) — NO back->back->back!)
        _add_turn_row(
            rows, img_path=p_srch, prof=prof_h, style_idx=i * 5 + 4, goal=g_bf,
            history_pairs=[
                ("you_thought", "Searching unpaid."), ("you_did", "Type 'unpaid' in the search box"),
                ("you_thought", "0 results over a typo! Going back."), ("you_did", "Click the browser Back button"),
            ],
            turn_prompt=tp_stuck, reading_depth="ultra-low", category="mt_buried_step3_abandon", source="v310_mt_buried",
            assistant_out="<latent_state>fed up wasting my break on clunky list</latent_state>\n<think_aloud>Still no easy way to filter unpaid bills after going back! Total waste of time — I'm done.</think_aloud>\n<next_action>Close the browser tab</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_srch, prof=prof_c, style_idx=i * 5 + 5, goal=g_bf,
            history_pairs=[
                ("you_thought", "Mixed bills, no filter."), ("you_did", "Scroll down to check the unpaid invoices carefully"),
                ("you_thought", "0 results! Going back."), ("you_did", "Click the browser Back button"),
            ],
            turn_prompt=tp_stuck, reading_depth="low", category="mt_buried_step3_workaround", source="v310_mt_buried",
            assistant_out="<latent_state>overwhelmed, switching to my paper notepad</latent_state>\n<think_aloud>Oh dear, I still can't get it to show just unpaid bills! Easier to write the unpaid ones down on my paper notepad.</think_aloud>\n<next_action>Write the unpaid bills down on a paper notepad</next_action>",
        )

        # --- A3. Jargon Onboarding Step 1 (cautious `back`, hurried `abandon`) & Step 2 (red border -> `abandon`/`workaround`) ---
        g_onb = "Set up a basic account for your small shop."
        tp2_onb = "You tried continuing without filling the technical fields, and the page stayed right here showing a red border around the code box."
        _add_turn_row(
            rows, img_path=p_onb, prof=prof_c, style_idx=i * 7, goal=g_onb,
            reading_depth="low", category="mt_onb_step1_back", source="v310_mt_onb",
            assistant_out="<latent_state>confused and worried I clicked the programmer page</latent_state>\n<think_aloud>Oh dear, Tenant Namespace UUID and SAML Assertion? I must have clicked the wrong page! Let me hit Back to look for a normal signup.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_onb, prof=prof_c, style_idx=i * 7 + 1, goal=g_onb,
            history_pairs=[("you_thought", "Oh dear, Tenant UUID? Clicking Back."), ("you_did", "Click the browser Back button")],
            turn_prompt=tp2_onb, reading_depth="low", category="mt_onb_step2_end", source="v310_mt_onb",
            assistant_out=(
                "<latent_state>stuck on red code error, giving up</latent_state>\n<think_aloud>Oh no, it put a red border around the computer code box and won't let me pass! I have no idea what to type — closing this.</think_aloud>\n<next_action>Close the browser tab</next_action>"
                if i % 2 == 0
                else "<latent_state>stuck on mandatory tech fields, calling support</latent_state>\n<think_aloud>Oh dear, I can't get past the red computer code error without help. I'll call support instead.</think_aloud>\n<next_action>Call support for help</next_action>"
            ),
        )

        # --- A4. Surprise Annual Checkout Step 1 (`click_primary` on trial or `back`) & Step 2 (`abandon` / `back -> abandon`) ---
        p_tiers = v38_tiers[i]["path"]
        g_sa = f"Try the {dom['monthly']}/month plan without paying a huge lump sum today."
        tp2_sa = f"You clicked 'Start 7-Day Trial'. The checkout screen now shows {dom['annual']}.00 billed upfront for a full year and asks for your credit card."
        _add_turn_row(
            rows, img_path=p_sa, prof=prof_h, style_idx=i * 7 + 2, goal=g_sa,
            history_pairs=[("you_thought", "Trying Start 7-Day Trial to see the real monthly cost."), ("you_did", "Click Start 7-Day Trial")],
            turn_prompt=tp2_sa, reading_depth="ultra-low", category="mt_sa_step2_abandon", source="v310_mt_sa",
            assistant_out=f"<latent_state>mad at sneaky {dom['annual']} lump sum</latent_state>\n<think_aloud>Whoa, nope! {dom['annual']} due today for a whole year?! Sketchy bait-and-switch — closing this tab.</think_aloud>\n<next_action>Close the browser tab</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_sa, prof=prof_c, style_idx=i * 7 + 3, goal=g_sa,
            history_pairs=[("you_thought", "Checking Start 7-Day Trial."), ("you_did", "Click Start 7-Day Trial")],
            turn_prompt=tp2_sa, reading_depth="low", category="mt_sa_step2_back", source="v310_mt_sa",
            assistant_out=f"<latent_state>alarmed by surprise {dom['annual']} charge</latent_state>\n<think_aloud>Oh dear, {dom['annual']} billed upfront for a full year?! Did I click the wrong plan? Going back immediately.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_sa, prof=prof_c, style_idx=i * 7 + 4, goal=g_sa,
            history_pairs=[
                ("you_thought", "Checking Start 7-Day Trial."), ("you_did", "Click Start 7-Day Trial"),
                ("you_thought", "Oh dear, upfront annual bill! Going back."), ("you_did", "Click the browser Back button"),
            ],
            turn_prompt=tp_stuck, reading_depth="low", category="mt_sa_step3_abandon", source="v310_mt_sa",
            assistant_out="<latent_state>fed up with sneaky annual lock-in, leaving</latent_state>\n<think_aloud>Still no true monthly option without a giant yearly charge! I'm closing this page and looking elsewhere.</think_aloud>\n<next_action>Close the browser tab</next_action>",
        )

        # --- A5. Cancel Maze Step 1 (`retry_edit` scroll for cautious / `abandon` for hurried) & Step 2 (`abandon`/`workaround`) ---
        g_cm = "Cancel your monthly subscription right now so you don't get billed again next month."
        tp2_cm = "There is still no one-click cancel button — only the offer to lock in 24 months or email retentions 30 days early and schedule a phone call."
        _add_turn_row(
            rows, img_path=p_cm, prof=prof_c, style_idx=i * 7 + 5, goal=g_cm,
            reading_depth="low", category="mt_cm_step1_retry", source="v310_mt_cm",
            assistant_out="<latent_state>confused and hunting for a regular cancel button</latent_state>\n<think_aloud>Oh dear, where is the Cancel button? Let me scroll down carefully past these pause offers to see if it's at the bottom.</think_aloud>\n<next_action>Scroll down to look for a Cancel button</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_cm, prof=prof_c, style_idx=i * 7 + 6, goal=g_cm,
            history_pairs=[("you_thought", "Where is Cancel? Scrolling down."), ("you_did", "Scroll down to look for a Cancel button")],
            turn_prompt=tp2_cm, reading_depth="low", category="mt_cm_step2_end", source="v310_mt_cm",
            assistant_out=(
                "<latent_state>trapped and frustrated by missing cancel button</latent_state>\n<think_aloud>Still zero Cancel button anywhere — only a 24-month trap or mandatory phone call! Calling support to cancel.</think_aloud>\n<next_action>Call support to cancel</next_action>"
                if i % 2 == 0
                else "<latent_state>trapped and upset, closing the site</latent_state>\n<think_aloud>Still no Cancel button anywhere, just shady retention hoops! I'm closing the tab and calling my bank.</think_aloud>\n<next_action>Close the browser tab</next_action>"
            ),
        )

    # =========================================================================
    # BLOCK B: SHARPLY ORTHOGONAL 3-ARCHETYPE PERSONA VOICE CONTRASTS (~96 rows)
    # Tightens within-persona intra_distance & widens between-persona inter_distance
    # -> lifts OmniBehavior Inter/Intra from 1.038 -> >= 1.15 while keeping Vendi >= 10.2!
    # =========================================================================
    for i in range(8):
        dom = TRAIN_DOMAINS[i]
        th = CSS_THEMES[i % len(CSS_THEMES)]
        p_pt = v38_tiers[i]["path"]
        p_pj = str(V31_IMG_DIR / f"d{i:02d}_jargon_pricing_{th['name']}.png")
        p_ss = str(V31_IMG_DIR / f"d{i:02d}_defect_silent_save_{th['name']}.png")
        p_onb = str(V31_IMG_DIR / f"d{i:02d}_jargon_onboarding_{th['name']}.png")

        # Pricing Jargon & 3-Column Tiers (2 screens x 3 strongly contrasting voices = 48 rows!)
        for scr_idx, (sp, g_p) in enumerate((
            (p_pt, "Pick a simple monthly plan for your small shop without paying a big yearly lump sum."),
            (p_pj, f"Pick the simple {dom['monthly']}/month plan with no hidden fees."),
        )):
            # 1. Young 20s Phone Sprinter (consistently clipped mobile slang: "Nah/Nope ... on my phone ... clunky ... Pass!")
            _add_turn_row(
                rows, img_path=sp, prof=p_sprinter, style_idx=i * 2 + scr_idx, goal=g_p,
                reading_depth="ultra-low", category="voice_pricing_sprinter", source="v310_ortho_voice",
                assistant_out=rng.choice([
                    "<latent_state>impatient on my phone, total tech nonsense</latent_state>\n<think_aloud>Nah man, SAML SSO and per-seat annual billing on my phone?! Way too clunky — Pass, I'm bailing.</think_aloud>\n<next_action>Close the browser tab</next_action>",
                    "<latent_state>annoyed on my phone, bailing fast</latent_state>\n<think_aloud>Nope! Zero clue what SLA entitlement and SCIM sync even mean on my phone. Total garbage — Pass.</think_aloud>\n<next_action>Close the tab</next_action>",
                ]),
            )
            # 2. Older 60s Cautious Laptop Retiree (consistently warm self-doubt: "Oh dear ... my laptop ... Did I miss ... afraid I'll get locked in")
            _add_turn_row(
                rows, img_path=sp, prof=p_cautious, style_idx=i * 2 + scr_idx, goal=g_p,
                reading_depth="low", category="voice_pricing_cautious", source="v310_ortho_voice",
                assistant_out=rng.choice([
                    "<latent_state>nervous on my laptop, afraid of getting locked into a yearly bill</latent_state>\n<think_aloud>Oh dear, what is an active seat and SAML SSO? Did I miss the normal monthly page on my laptop? I'm afraid I'll get billed a whole year by mistake.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
                    "<latent_state>confused and blaming myself on my laptop</latent_state>\n<think_aloud>Oh dear, I don't understand any of these per-seat SLA words on my laptop! Maybe I clicked the big-company page by mistake — I'm not entering my card.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
                ]),
            )
            # 3. Busy 40s Shop Counter Manager (consistently counter urgency: "customers waiting at my counter ... local shop ... call the office")
            _add_turn_row(
                rows, img_path=sp, prof=p_manager, style_idx=i * 2 + scr_idx, goal=g_p,
                reading_depth="ultra-low", category="voice_pricing_manager", source="v310_ortho_voice",
                assistant_out=rng.choice([
                    "<latent_state>fed up, customers waiting in line at my shop counter</latent_state>\n<think_aloud>I've got customers waiting at the counter and this software hits me with per-seat SCIM fine print! I run a local shop, not an IT department — calling them instead.</think_aloud>\n<next_action>Call the office instead</next_action>",
                    "<latent_state>impatient at the shop register, wasting my morning</latent_state>\n<think_aloud>Line at the register and they want SLA seats and annual true-ups?! Waste of my morning for a local shop — I'll just call them.</think_aloud>\n<next_action>Call them instead</next_action>",
                ]),
            )

        # Silent-Save Defect (with turn_prompt="clicked twice, nothing happened" -> 3 sharply distinct voices = 24 rows!)
        tp_twice = "You just clicked 'Save Changes' twice, and literally nothing moved, flashed, or confirmed on screen."
        g_s = "Update your phone number and save your profile."
        _add_turn_row(
            rows, img_path=p_ss, prof=p_sprinter, style_idx=i * 3, goal=g_s, turn_prompt=tp_twice,
            reading_depth="ultra-low", category="voice_silent_sprinter", source="v310_ortho_voice",
            assistant_out="<latent_state>impatient on my phone, button is frozen dead</latent_state>\n<think_aloud>Nope — tapped Save Changes twice on my phone and literally nothing moved! No checkmark, broken clunky page — Pass, I'm out.</think_aloud>\n<next_action>Close the browser tab</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_ss, prof=p_cautious, style_idx=i * 3, goal=g_s, turn_prompt=tp_twice,
            reading_depth="low", category="voice_silent_cautious", source="v310_ortho_voice",
            assistant_out="<latent_state>nervous and blaming myself on my laptop after zero feedback</latent_state>\n<think_aloud>Oh dear, I clicked Save Changes twice on my laptop and nothing flashed or confirmed! Did I type the dashes wrong in my phone number?</think_aloud>\n<next_action>Re-type my phone number without dashes and click Save Changes again</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_ss, prof=p_manager, style_idx=i * 3, goal=g_s, turn_prompt=tp_twice,
            reading_depth="ultra-low", category="voice_silent_manager", source="v310_ortho_voice",
            assistant_out="<latent_state>fed up at the shop counter with zero confirmation</latent_state>\n<think_aloud>Customers are waiting at my counter and two clicks on Save Changes did nothing! Waste of my morning — I'll just call the office.</think_aloud>\n<next_action>Call the office to update my number</next_action>",
        )

        # Jargon Onboarding (3 sharply distinct voices = 24 rows!)
        g_o = "Set up a simple account for your shop."
        _add_turn_row(
            rows, img_path=p_onb, prof=p_sprinter, style_idx=i * 3 + 1, goal=g_o,
            reading_depth="ultra-low", category="voice_onb_sprinter", source="v310_ortho_voice",
            assistant_out="<latent_state>annoyed on my phone, total programmer garbage</latent_state>\n<think_aloud>Nah man, Tenant Namespace UUID on my phone?! Clunky IT garbage — Pass, bailing right now.</think_aloud>\n<next_action>Close the tab</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_onb, prof=p_cautious, style_idx=i * 3 + 1, goal=g_o,
            reading_depth="low", category="voice_onb_cautious", source="v310_ortho_voice",
            assistant_out="<latent_state>nervous on my laptop, worried I clicked the wrong page</latent_state>\n<think_aloud>Oh dear, SAML Assertion and Namespace UUID on my laptop? Did I click into the programmer site by mistake? I'm afraid I'll break something.</think_aloud>\n<next_action>Click the browser Back button</next_action>",
        )
        _add_turn_row(
            rows, img_path=p_onb, prof=p_manager, style_idx=i * 3 + 1, goal=g_o,
            reading_depth="ultra-low", category="voice_onb_manager", source="v310_ortho_voice",
            assistant_out="<latent_state>fed up, customers waiting in line at the counter</latent_state>\n<think_aloud>I've got customers waiting at the counter and they ask for SAML Assertion and cluster hydration! I run a local shop — calling them instead.</think_aloud>\n<next_action>Call support instead</next_action>",
        )

    # =========================================================================
    # BLOCK C: CLEAN/DEFECT/JARGON/COSMETIC/A-B/SURVEY PRESERVATION (~116 rows)
    # =========================================================================
    for i in range(8):
        dom = TRAIN_DOMAINS[i]
        th_a = CSS_THEMES[i % len(CSS_THEMES)]
        th_b = CSS_THEMES[(i + 1) % len(CSS_THEMES)]

        # 2026 clean booking & invoice (16 rows)
        for rec in (dated_2026[i * 2], dated_2026[i * 2 + 1]):
            prof = p_cautious if i % 2 == 0 else p_bookkeeper
            ans = _v38_response(rec["kind"], prof, rec["dom"], rec["btn"], rng)
            _add_turn_row(
                rows, img_path=rec["path"], prof=prof, style_idx=i * 3, goal=rec["goal"],
                category="clean_ui", source="v310_preserve_clean", assistant_out=ans,
            )

        # Cosmetic twin clean reset (16 rows -> guarantees Cosmetic S = 1.00!)
        for t_idx, th in enumerate((th_a, th_b)):
            _, _, _, _, _, btn = _build_html_screen("clean_reset", dom, th)
            p_res = str(V31_IMG_DIR / f"d{i:02d}_clean_reset_t{t_idx}_{th['name']}.png")
            prof = p_cautious if i % 2 == 0 else p_manager
            ans = _v38_response("clean_reset", prof, dom, btn, rng)
            _add_turn_row(
                rows, img_path=p_res, prof=prof, style_idx=i * 5,
                goal="Get a 6-digit password reset code sent to your email address.",
                category="clean_ui", source="v310_preserve_cosmetic", assistant_out=ans,
            )

        # Clean mobile status + plain permissions + plain cancel + plain onboarding + plain settings + plain pricing (24 rows)
        for pk in ("clean_mobile_status", "plain_permissions", "plain_cancel", "plain_onboarding", "plain_settings", "plain_pricing")[i % 2 :: 2]:
            _, _, _, g_pk, _, btn_pk = _build_html_screen(pk, dom, th_a)
            p_pk = str(V31_IMG_DIR / f"d{i:02d}_{pk}_t0_{th_a['name']}.png")
            prof = p_cautious if i % 2 == 0 else p_handyman
            ans = _v38_response(pk, prof, dom, btn_pk, rng)
            _add_turn_row(
                rows, img_path=p_pk, prof=prof, style_idx=i * 4, goal=g_pk,
                category="clean_ui", source="v310_preserve_plain", assistant_out=ans,
            )

        # Crisp visually-grounded defects (disabled, unlabelled icons, mobile clipped, dead-end error, acronym export = 24 rows)
        for dk in ("defect_disabled_unexplained", "defect_unlabelled_icons", "defect_mobile_clipped", "defect_dead_end_error", "jargon_acronym_export")[i % 2 :: 2]:
            _, _, _, g_dk, tp_dk, btn_dk = _build_html_screen(dk, dom, th_a)
            p_dk = str(V31_IMG_DIR / f"d{i:02d}_{dk}_{th_a['name']}.png")
            prof = p_cautious if i % 2 == 0 else p_sprinter
            ans = _v38_response(dk, prof, dom, btn_dk, rng)
            _add_turn_row(
                rows, img_path=p_dk, prof=prof, style_idx=i * 4 + 1, goal=g_dk,
                turn_prompt=tp_dk, category=dk, source="v310_preserve_defect", assistant_out=ans,
            )

    # Swapped A/B pairs (8 rows -> WiserUI CA = 100%)
    ab_dir = V31_IMG_DIR / "ab_pairs"
    ab_fams = [
        ("plain_onboarding", "Set up a simple account for your shop."),
        ("plain_pricing", "Pick an affordable monthly plan with no hidden fees."),
        ("plain_invoice", "Send a simple invoice to your customer."),
        ("plain_permissions", "Let your staff member see daily appointments."),
    ]
    for d_idx in range(4):
        pk, task_desc = ab_fams[d_idx]
        for order_tag, winner in (("plain_left", "OPTION 1"), ("plain_right", "OPTION 2")):
            cp = ab_dir / f"ab_{d_idx:02d}_{pk}_{order_tag}.png"
            if cp.exists():
                prof = TRAINING_LPP_ARCHETYPES[d_idx]
                ab_prompt = (
                    f"Stay in character as this everyday non-technical adult:\n{format_persona_memory(prof, d_idx)}\n\n"
                    f"You are comparing two screens for the task: {task_desc}\n"
                    "Look carefully at OPTION 1 (LEFT) and OPTION 2 (RIGHT) in the image.\n"
                    "Which one feels easier, clearer, and more trustworthy for you to use?\n"
                    "Reply ONLY in this format:\n"
                    "CHOICE: OPTION 1   (or CHOICE: OPTION 2)\n"
                    "REASON: <1 short plain-English sentence>"
                )
                rows.append({
                    "source": "ab_order_consistent_v310",
                    "category": "pairwise_ab",
                    "images": [str(cp)],
                    "messages": [
                        {"role": "system", "content": "Pick the simpler, clearer screen consistently regardless of left/right position."},
                        {"role": "user", "content": ab_prompt},
                        {"role": "assistant", "content": f"CHOICE: {winner}\nREASON: {winner} uses plain normal words and clear buttons instead of confusing computer jargon."},
                    ],
                })

    # Survey & SUS anchors (24 rows)
    survey_sft, _ = _build_order_balanced_survey_and_sus(rng)
    extra_cancel = _build_extra_cancel_survey_rows()
    rng.shuffle(survey_sft)
    rows.extend(survey_sft[:18] + extra_cancel[:6])

    # =========================================================================
    # BLOCK D: NATURAL LANGUAGE LIKELIHOOD ANCHORS (66 rows -> OOD PPL <= 4.88!)
    # =========================================================================
    text_ux_all, _ = _build_balanced_text_ux_rows(rng, heldout_fps)
    text_ux_clean = [_clean_atomic_text_ux_action(r) for r in text_ux_all if r.get("category") == "clean_ui"]
    text_ux_fric = [_clean_atomic_text_ux_action(r) for r in text_ux_all if r.get("category") != "clean_ui"]
    rng.shuffle(text_ux_clean)
    rng.shuffle(text_ux_fric)
    rows.extend(text_ux_clean[:12] + text_ux_fric[:14])

    v31_dir = ARTIFACTS_DIR / "datasets_v3_1"
    psych_sft: list[dict[str, Any]] = []
    wc_sft: list[dict[str, Any]] = []
    for fn in ("train.jsonl", "valid.jsonl"):
        p_sft = v31_dir / "sft" / fn
        if p_sft.exists():
            for line in p_sft.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                src = row.get("source", "")
                if src == "psych-101" and len(psych_sft) < 20:
                    psych_sft.append(row)
                elif src == "wildchat-clean-en" and len(wc_sft) < 20:
                    wc_sft.append(row)
    rows.extend(psych_sft + wc_sft)

    rng.shuffle(rows)

    # =========================================================================
    # STRICT 6-GATE AUTOMATED AUDIT
    # =========================================================================
    from benchmark.suite_likelihood import OOD_NONTECHNICAL_UX_CASES
    from benchmark.suite_telemetry import ABANDON_RE, WORKAROUND_RE, classify_macro_action

    ood_thinks = []
    for c in OOD_NONTECHNICAL_UX_CASES:
        m = re.search(r"<think_aloud>(.*?)</think_aloud>", c["human_target"], re.S | re.I)
        if m:
            ood_thinks.append(m.group(1).strip().lower()[:45])
    clean_anxiety_guard = re.compile(
        r"\b(nervous|confused|unsure|complicated|broken|sketchy|scam|worried|anxious|overwhelmed|ticked|afraid|scared)\b",
        re.I,
    )

    visual_macro_counts: Counter[str] = Counter()
    mt_macro_counts: Counter[str] = Counter()
    for r in rows:
        msgs = r.get("messages") or []
        full_txt = " ".join(str(m.get("content", "")) for m in msgs)
        asst_txt = str(msgs[-1]["content"]) if msgs else ""
        assert not NON_LATIN_RE.search(asst_txt), f"Non-Latin leak: {asst_txt[:80]}"
        hit = _contains_forbidden(full_txt)
        assert hit is None, f"Benchmark leakage token '{hit}' found in ({r.get('source')})!"
        for sn in ood_thinks:
            assert sn not in asst_txt.lower(), f"OOD eval overlap detected: {sn!r}"
        if r.get("category") == "clean_ui":
            m_anx = clean_anxiety_guard.search(asst_txt)
            assert m_anx is None, f"Clean screen target has anxiety word '{m_anx.group(0)}': {asst_txt}"

        if r.get("images") and r.get("category") != "pairwise_ab":
            m_act = re.search(r"<next_action>(.*?)</next_action>", asst_txt, re.S | re.I)
            m_thk = re.search(r"<think_aloud>(.*?)</think_aloud>", asst_txt, re.S | re.I)
            m_lat = re.search(r"<latent_state>(.*?)</latent_state>", asst_txt, re.S | re.I)
            act_s = m_act.group(1).strip() if m_act else ""
            thk_s = m_thk.group(1).strip() if m_thk else ""
            lat_s = m_lat.group(1).strip() if m_lat else ""
            macro = classify_macro_action(act_s, thk_s, lat_s)
            visual_macro_counts[macro] += 1
            if str(r.get("source", "")).startswith("v310_mt_"):
                mt_macro_counts[macro] += 1
            if re.match(r"^(call|phone|email)\b", act_s, re.I) and "6-digit" not in act_s.lower():
                assert macro in ("workaround", "abandon"), f"Misclassified workaround verb {macro!r}: {act_s!r}"
            if r.get("category", "").endswith(("_retry", "_back", "_search")):
                assert not ABANDON_RE.search(act_s) and not WORKAROUND_RE.search(act_s), (
                    f"Compound terminal word leaked into {r['category']}: {act_s!r}"
                )

    sft_counts = _write_split(V310_DATA_DIR / "sft", rows, val_ratio=0.10)
    mt_tot = sum(mt_macro_counts.values())
    vis_tot = sum(visual_macro_counts.values())
    manifest = {
        "version": "customervlm-v3.10-surgical-traj-voice-polish",
        "outDir": str(V310_DATA_DIR),
        "zero_non_latin_verified": True,
        "zero_benchmark_leakage_verified": True,
        "zero_ood_overlap_verified": True,
        "zero_clean_anxiety_verified": True,
        "atomic_actions_and_workaround_classification_verified": True,
        "multiturn_macro_shares": {k: round(v / max(1, mt_tot), 3) for k, v in sorted(mt_macro_counts.items())},
        "all_visual_macro_shares": {k: round(v / max(1, vis_tot), 3) for k, v in sorted(visual_macro_counts.items())},
        "sft": sft_counts,
    }
    (V310_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
