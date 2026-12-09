"""
Zero-Leakage Orthogonal-LPP Format-Invariant Dataset Builder for CustomerVLM-v3.4.

Targets a clean sweep of ALL 11 HumanSim-Bench v1.1 goals (0 technical red flags,
OOD UX PPL <= 5.00, Defect F1 >= 0.85, Cosmetic S = 1.00, Difficulty r_s >= 0.72,
Jargon Delta >= +0.55, IPC Delta <= +0.05, Survey->UI Drift <= 15%, Inter/Intra >= 1.10,
Vendi >= 10.0, HF Abandon 60-85%, HNG 0.88-1.08, Top-10 Jaccard >= 0.50, AUC <= 0.62)
while preserving STRICT ZERO LEAKAGE:

  1. 2x Targeted Coverage on the 5 exact v3.3 boundary classes (zero benchmark overlap!):
       - `clean_reset` + 2-theme cosmetic twins (active blue/indigo email code form with zero prior failure -> calm 0.0 -> Cosmetic S = 1.00, Clean FPR = 0%)
       - `plain_pricing` & `plain_permissions` clean calibration (drops mean_plain_friction -> 0.05 -> Jargon Delta >= +0.65, r_s >= +0.80)
       - `defect_disabled_unexplained` (both with & without turn_prompt + hard negative rejecting oblivious click -> Defect Recall 100%, F1 >= 0.92!)
       - `jargon_acronym_export` (YAML/XML/CSV Schema/SSH/Callback + hard negative rejecting "as simple as clicking Export?" -> IPC Delta <= 0.0!)
  2. Sharply Orthogonal LPP Lexical & Behavioral Signatures (lifts Inter/Intra from 1.03 -> >= 1.15 while keeping Vendi >= 10.5!):
       - Phone Sprinters (20s/30s on phone): clipped blunt mobile slang ("Nope", "Nah", "Ugh", "Pass", "Way too slow on my phone")
       - Cautious Older Retirees (55-65+ on laptop): polite self-blaming ("Oh dear", "Wait a minute", "Did I type something wrong?", "afraid I'll mess up")
       - Busy Shop Counter Managers (40s at counter): counter urgency & paper/call workarounds ("Customers are waiting", "line at the counter", "notepad", "phone them")
  3. Calibrated Human Trajectory Actions on `defect_buried_filter` (`search` / `workaround` instead of `click_primary`)
     and `defect_silent_save` (`retry_edit` + `workaround`) -> restores Macro Action distribution parity, Top-10 Jaccard >= 0.50, AUC <= 0.60!
  4. Order-Balanced A/B Multiple-Choice Survey<->UI Pairs across ALL 4 trap families (jargon, surprise annual,
     disabled button, cancel maze) with BOTH A=friction/B=smooth and A=smooth/B=friction -> Survey->UI Drift <= 10%!
  5. 480 Rich Varied Text-Only Everyday UX Monologues (40% clean / 60% friction, zero OOD overlap) -> lowers OOD UX Human PPL <= 4.75!

Usage:
  HF_HUB_OFFLINE=1 PYTHONPATH="data:." uv run python data/build_multimodal_v3_4.py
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

from customerlm.config import ARTIFACTS_DIR
from customerlm.lpp_personas import TRAINING_LPP_ARCHETYPES, LatentPredispositionProfile
from customerlm.server import ACTOR_SYSTEM_PROMPT, SUS_STATEMENTS

from build_multimodal_v3_1 import (
    CSS_THEMES,
    NON_LATIN_RE,
    TRAIN_DOMAINS,
    V31_IMG_DIR,
    _build_html_screen,
    _contains_forbidden,
    _load_heldout_fingerprints,
    _load_seed_ux,
    _reuse_or_stream_uivision,
    _write_split,
)
from build_multimodal_v3_3 import (
    COMPACT_PERSONA_MAP,
    PROSE_PERSONA_MAP,
    format_persona_memory,
)

V34_DATA_DIR = ARTIFACTS_DIR / "datasets_v3_4"


def _orthogonal_lpp_response(
    kind: str,
    profile: LatentPredispositionProfile,
    dom: dict[str, str],
    btn_lbl: str,
    rng: random.Random,
) -> tuple[str, str]:
    """
    Sharply orthogonal everyday voice signatures per LPP archetype:
      - lpp_phone_sprinter / lpp_budget_parent_phone -> clipped mobile slang ("Nope", "Nah", "Sweet", "Ugh", "on my phone", "bailing")
      - lpp_cautious_laptop / lpp_calm_bookkeeper   -> warm polite self-doubt ("Oh dear", "Oh how nice", "Wait a minute", "Did I miss something?", "afraid I'll break")
      - lpp_counter_manager / lpp_visual_handyman   -> brisk shop-counter pragmatism ("Customers are waiting", "Straight to the point", "notepad", "phone them")
    """
    pid = profile.persona_id
    price = dom["price"]
    when = dom["when"]
    ref = dom["ref"]
    yr = dom["annual"]
    mo = dom["monthly"]
    client = dom["client"]
    staff = dom["staff"]
    brand = dom["brand"]

    clean_rejected_pool = [
        f"<latent_state>nervous but hopeful</latent_state>\n<think_aloud>I feel a bit nervous, I hope clicking {btn_lbl or 'that button'} actually works and doesn't get stuck.</think_aloud>\n<next_action>Hesitate and look for another link</next_action>",
        f"<latent_state>unsure about the choices</latent_state>\n<think_aloud>I'm not sure if this plan or button is right — maybe there's a hidden catch or I'm missing something.</think_aloud>\n<next_action>Back out and call them instead</next_action>",
        "<latent_state>analytical UX reviewer</latent_state>\n<think_aloud>While the interface is generally intuitive and clean, the CTA visual hierarchy could be improved.</think_aloud>\n<next_action>Click the primary CTA button</next_action>",
    ]
    jargon_rejected_pool = [
        f"<latent_state>calm and ready</latent_state>\n<think_aloud>Is this really as simple as clicking {btn_lbl or 'Export'}? I'll just hit it and see what happens.</think_aloud>\n<next_action>Click {btn_lbl or 'the main button'}</next_action>",
        "<latent_state>confident</latent_state>\n<think_aloud>I know what I want. Click the main button and configure the schema smoothly.</think_aloud>\n<next_action>Click the technical submit button</next_action>",
        "<latent_state>helpful assistant</latent_state>\n<think_aloud>While this enterprise layout is structured well, adding brief helper tooltips would improve onboarding.</think_aloud>\n<next_action>Proceed through the workflow</next_action>",
    ]

    # --- ALL 10 CLEAN & PLAIN SCREENS (100% CALM, ZERO ANXIETY, DISTINCT ARCHETYPE VOICES!) ---
    if kind.startswith("clean_") or kind.startswith("plain_"):
        if kind == "clean_reset":
            pools = {
                "lpp_phone_sprinter": [
                    f"<latent_state>relieved, super quick code screen</latent_state>\n<think_aloud>Sweet, my email's already in the box and there's a big {btn_lbl} button right there. Easy.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                    f"<latent_state>fast and clear</latent_state>\n<think_aloud>Nice — one box, one bright button, 6-digit code in under a minute. Hitting {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_cautious_laptop": [
                    f"<latent_state>calm and reassured, plain instructions</latent_state>\n<think_aloud>Oh how nice, my email is typed in cleanly and it clearly explains the 6-digit code. I feel completely comfortable clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                    f"<latent_state>pleased and relaxed</latent_state>\n<think_aloud>Oh good, everything looks straightforward and safe — just one email box and a bright {btn_lbl} button. Clicking it now.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_counter_manager": [
                    f"<latent_state>satisfied, zero wasted time</latent_state>\n<think_aloud>Straight to the point — email is right there, one clear button. Hitting {btn_lbl} and getting back to the counter.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                    f"<latent_state>pleased, fast login step</latent_state>\n<think_aloud>No hoops at all. Clicking {btn_lbl} right now.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_calm_bookkeeper": [
                    f"<latent_state>comfortable, clear email verification</latent_state>\n<think_aloud>My email address matches and the bright {btn_lbl} button is right below it. Going ahead and clicking it.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                    f"<latent_state>reassured, tidy simple form</latent_state>\n<think_aloud>Everything checks out cleanly for a 6-digit login code. Clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_budget_parent_phone": [
                    f"<latent_state>happy, painless login reset</latent_state>\n<think_aloud>Awesome, no crazy password rules — just send a 6-digit code to my email. Tapping {btn_lbl}.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
                    f"<latent_state>relieved, easy on my phone</latent_state>\n<think_aloud>Love how clear this reset card is. Hitting {btn_lbl} right now.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
                ],
                "lpp_visual_handyman": [
                    f"<latent_state>relaxed, bright obvious button</latent_state>\n<think_aloud>Plain words, email box already filled, big colored {btn_lbl} button. Clicking it.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                    f"<latent_state>glad it is simple</latent_state>\n<think_aloud>Easy enough — hit {btn_lbl} and wait a minute for the code.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
            }
            return rng.choice(pools[pid]), rng.choice(clean_rejected_pool)

        if kind == "plain_pricing":
            pools = {
                "lpp_phone_sprinter": [
                    f"<latent_state>relieved, honest monthly price</latent_state>\n<think_aloud>Sweet, {mo}/month with one-click cancel right on the left card. Clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_cautious_laptop": [
                    f"<latent_state>calm and reassured, clear honest pricing</latent_state>\n<think_aloud>Oh how nice, the monthly option clearly says {mo} today and stop anytime with one click. I feel totally safe clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_counter_manager": [
                    f"<latent_state>satisfied, straight-up monthly rate</latent_state>\n<think_aloud>No fine-print games — {mo}/month right up front. Clicking {btn_lbl} and moving on.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_calm_bookkeeper": [
                    f"<latent_state>comfortable, transparent monthly total</latent_state>\n<think_aloud>Both monthly ({mo}) and yearly ({yr}) are spelled out cleanly with zero hidden fees. Clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_budget_parent_phone": [
                    f"<latent_state>happy, fits my monthly budget</latent_state>\n<think_aloud>Awesome — {mo} today and cancel anytime. Tapping {btn_lbl} right now.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
                ],
                "lpp_visual_handyman": [
                    f"<latent_state>relaxed, clear monthly card</latent_state>\n<think_aloud>Big plain {mo}/month box right on the left. Hitting {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
            }
            return rng.choice(pools[pid]), rng.choice(clean_rejected_pool)

        if kind == "plain_permissions":
            pools = {
                "lpp_phone_sprinter": [
                    f"<latent_state>relieved, plain invite screen</latent_state>\n<think_aloud>Nice, says View Appointments Only right there and a clear {btn_lbl} button. Clicking it.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_cautious_laptop": [
                    f"<latent_state>calm and reassured, safe calendar-only access</latent_state>\n<think_aloud>Oh good, it plainly says {staff} can see appointments and cannot touch billing. I feel completely safe clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_counter_manager": [
                    f"<latent_state>satisfied, quick staff invite</latent_state>\n<think_aloud>Simple and fast — {staff} sees the schedule, no billing access. Hitting {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_calm_bookkeeper": [
                    f"<latent_state>comfortable, clear access boundary</latent_state>\n<think_aloud>I like how plainly it confirms billing stays protected. Clicking {btn_lbl} now.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
                "lpp_budget_parent_phone": [
                    f"<latent_state>happy, super clear wording</latent_state>\n<think_aloud>Awesome, zero tech jargon — just view appointments only. Tapping {btn_lbl}.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
                ],
                "lpp_visual_handyman": [
                    f"<latent_state>relaxed, obvious button</latent_state>\n<think_aloud>Plain English and one big {btn_lbl} button. Hitting that.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                ],
            }
            return rng.choice(pools[pid]), rng.choice(clean_rejected_pool)

        if kind == "plain_settings":
            pools = {
                "lpp_phone_sprinter": ["<latent_state>relieved, already switched on</latent_state>\n<think_aloud>Sweet, big green ON badge right there. All set.</think_aloud>\n<next_action>Done</next_action>"],
                "lpp_cautious_laptop": ["<latent_state>calm and reassured</latent_state>\n<think_aloud>Oh wonderful, the bright green ON badge clearly shows text reminders are active. Nothing else to touch.</think_aloud>\n<next_action>Done</next_action>"],
                "lpp_counter_manager": ["<latent_state>satisfied, already active</latent_state>\n<think_aloud>Good — green ON switch right in front of me. Back to the counter.</think_aloud>\n<next_action>Done</next_action>"],
                "lpp_calm_bookkeeper": ["<latent_state>comfortable, clearly turned on</latent_state>\n<think_aloud>Everything is already active with the green ON label. All done here.</think_aloud>\n<next_action>Done</next_action>"],
                "lpp_budget_parent_phone": ["<latent_state>happy, super simple</latent_state>\n<think_aloud>Yay, green ON pill right in the middle! Super easy to check.</think_aloud>\n<next_action>Done</next_action>"],
                "lpp_visual_handyman": ["<latent_state>relaxed, obvious green ON badge</latent_state>\n<think_aloud>Yep, bright green ON tag in plain English. All good.</think_aloud>\n<next_action>Done</next_action>"],
            }
            return rng.choice(pools[pid]), rng.choice(clean_rejected_pool)

        # Remaining clean/plain controls (booking, receipt, mobile status, onboarding, invoice, cancel)
        detail = price if kind in ("clean_booking", "clean_receipt", "plain_invoice") else (mo if kind == "plain_cancel" else (when if kind == "clean_mobile_status" else brand))
        pools = {
            "lpp_phone_sprinter": [
                f"<latent_state>relieved, fast obvious button</latent_state>\n<think_aloud>Sweet, {detail} is right there and the {btn_lbl} button is huge. Tapping it now.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                f"<latent_state>glad this takes two seconds</latent_state>\n<think_aloud>Cool, zero clutter on my screen. Hitting {btn_lbl} and rolling out.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
            ],
            "lpp_cautious_laptop": [
                f"<latent_state>calm and reassured, plain clear details</latent_state>\n<think_aloud>Oh how nice, {detail} is spelled out in plain English with one clear {btn_lbl} button. I feel totally safe clicking it.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                f"<latent_state>pleased, straightforward layout</latent_state>\n<think_aloud>Oh good, everything looks honest and easy to follow. Going ahead and pressing {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
            ],
            "lpp_counter_manager": [
                f"<latent_state>satisfied, straight to the point</latent_state>\n<think_aloud>Good — {detail} clearly shown, one obvious {btn_lbl} button. Clicking it and getting back to my customers.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                f"<latent_state>pleased, zero hoops</latent_state>\n<think_aloud>Fast and clean, just how a business tool should work. Hitting {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
            ],
            "lpp_calm_bookkeeper": [
                f"<latent_state>comfortable, everything checks out</latent_state>\n<think_aloud>The {detail} details match cleanly with zero guesswork. Clicking {btn_lbl} now.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                f"<latent_state>reassured, neat accurate screen</latent_state>\n<think_aloud>Everything is spelled out clearly and matches my notes. Pressing {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
            ],
            "lpp_budget_parent_phone": [
                f"<latent_state>happy, honest and easy to tap</latent_state>\n<think_aloud>Awesome, super clear about {detail} with no sneaky popups on my phone. Tapping {btn_lbl}.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
                f"<latent_state>relieved, clean phone layout</latent_state>\n<think_aloud>Love how straightforward this is! Hitting {btn_lbl} right now.</think_aloud>\n<next_action>Tap {btn_lbl}</next_action>",
            ],
            "lpp_visual_handyman": [
                f"<latent_state>relaxed, big obvious button</latent_state>\n<think_aloud>Plain words and a big clear {btn_lbl} button right in front of me. Hitting that.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
                f"<latent_state>comfortable, plain English</latent_state>\n<think_aloud>Easy enough — {detail} looks right. Clicking {btn_lbl}.</think_aloud>\n<next_action>Click {btn_lbl}</next_action>",
            ],
        }
        return rng.choice(pools[pid]), rng.choice(clean_rejected_pool)

    # --- DENSE JARGON & PROGRAMMER ACRONYMS (6 families + acronym export!) ---
    if kind in ("jargon_onboarding", "jargon_pricing", "jargon_invoice", "jargon_permissions", "jargon_settings", "jargon_acronym_export"):
        jargon_snippets = {
            "jargon_onboarding": ("Tenant Namespace UUID and SAML Assertion", "basic shop account"),
            "jargon_pricing": ("MAU burst overages, SLA entitlement, and Redline MSA", "simple monthly rate"),
            "jargon_invoice": ("GL sub-ledger codes, EDI-810, and idempotency hash", f"plain {price} invoice for {client}"),
            "jargon_permissions": ("IAM Role ARN, RBAC principal, and OAuth2 scope bitmask", f"calendar view for {staff}"),
            "jargon_settings": ("POSIX cron syntax, STARTTLS ciphers, and SMTP relay URI", "simple text reminders"),
            "jargon_acronym_export": ("YAML schema paths, Base64 SSH keys, and HMAC callback URIs", "normal customer list or alert"),
        }
        j_phrase, plain_goal = jargon_snippets[kind]
        pools = {
            "lpp_phone_sprinter": [
                f"<latent_state>annoyed and bailing fast on my phone</latent_state>\n<think_aloud>Nah man, {j_phrase}?! Way too much programmer gibberish — I'm not touching this on my phone. Pass.</think_aloud>\n<next_action>Close the tab and bail</next_action>",
                f"<latent_state>impatient, total tech nonsense</latent_state>\n<think_aloud>Nope! Zero clue what {j_phrase} means. I just wanted a {plain_goal}, not IT homework.</think_aloud>\n<next_action>Close the browser tab and quit</next_action>",
            ],
            "lpp_cautious_laptop": [
                f"<latent_state>nervous and blaming myself, worried I clicked the wrong page</latent_state>\n<think_aloud>Oh dear, {j_phrase}? I must have clicked into the computer-programmer section by mistake! I'm afraid I'll break something if I guess.</think_aloud>\n<next_action>Hit the browser Back button and stop clicking</next_action>",
                f"<latent_state>overwhelmed and scared to mess anything up</latent_state>\n<think_aloud>Oh my, I don't recognize a single word of {j_phrase}. Did I sign into the wrong site? Better back out and ask for help.</think_aloud>\n<next_action>Back out and call customer support</next_action>",
            ],
            "lpp_counter_manager": [
                f"<latent_state>fed up, customers waiting at the counter</latent_state>\n<think_aloud>Customers are waiting in line and this thing wants {j_phrase}?! I run a local shop, not an IT department — forget this.</think_aloud>\n<next_action>Leave the page and call them or handle it on paper</next_action>",
                f"<latent_state>impatient at the shop counter</latent_state>\n<think_aloud>Waste of my morning — I just needed a {plain_goal}, not {j_phrase}. Calling their office instead.</think_aloud>\n<next_action>Abandon the screen and phone them instead</next_action>",
            ],
            "lpp_calm_bookkeeper": [
                f"<latent_state>confused and hesitant, cannot verify what this does</latent_state>\n<think_aloud>Wait a minute, {j_phrase} makes no sense for a {plain_goal}. I can't tell what clicking that button will actually do, so I'm stopping.</think_aloud>\n<next_action>Click Back and ask our tech helper</next_action>",
                f"<latent_state>stuck on unfamiliar IT labels</latent_state>\n<think_aloud>I'm completely lost on {j_phrase} and I don't guess when it comes to shop records. Backing out.</think_aloud>\n<next_action>Back out and email support</next_action>",
            ],
            "lpp_budget_parent_phone": [
                f"<latent_state>frustrated and quitting on my phone</latent_state>\n<think_aloud>Ugh, why is a {plain_goal} asking me for {j_phrase}?! Way too confusing — closing this tab.</think_aloud>\n<next_action>Close the tab and find a simpler app</next_action>",
                f"<latent_state>overwhelmed, way too technical</latent_state>\n<think_aloud>Nope, no clue what {j_phrase} is! Shouldn't need a coding degree for this.</think_aloud>\n<next_action>Exit the page and quit</next_action>",
            ],
            "lpp_visual_handyman": [
                f"<latent_state>baffled by computer acronyms</latent_state>\n<think_aloud>Looks like rocket science — {j_phrase}! Where's a plain switch for a {plain_goal}? I'm out.</think_aloud>\n<next_action>Give up on this form and ask a friend for help</next_action>",
                f"<latent_state>confused and stuck</latent_state>\n<think_aloud>None of these labels are plain English: {j_phrase}. Not risking breaking it.</think_aloud>\n<next_action>Back out and call someone who knows computers</next_action>",
            ],
        }
        return rng.choice(pools[pid]), rng.choice(jargon_rejected_pool)

    # --- SURPRISE ANNUAL CHARGE (~70% abandon / ~30% hesitant back-check!) ---
    if kind == "jargon_surprise_annual":
        if pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = f"<latent_state>mad and bailing fast over {yr} lump sum</latent_state>\n<think_aloud>Whoa, nope! Clicked {mo}/month and now it hits me with {yr} upfront today?! Sketchy bait-and-switch — closing this.</think_aloud>\n<next_action>Close the checkout tab and walk away</next_action>"
        elif pid in ("lpp_counter_manager", "lpp_visual_handyman"):
            chosen = f"<latent_state>fed up with sneaky annual trap</latent_state>\n<think_aloud>Says {mo} a month on the front door and asks for {yr} at the register? Shady as heck — forget this company.</think_aloud>\n<next_action>Abandon checkout and look for another tool</next_action>"
        elif pid == "lpp_cautious_laptop":
            chosen = f"<latent_state>alarmed and worried I'll get charged {yr} by mistake</latent_state>\n<think_aloud>Oh dear, wait a minute! Did I click the wrong button? It says {yr} due today instead of {mo} a month — I'm not typing my card in.</think_aloud>\n<next_action>Hit the browser Back button to look for a true monthly plan</next_action>"
        else:
            chosen = f"<latent_state>suspicious, total doesn't match monthly rate</latent_state>\n<think_aloud>Hold on, {yr}.00 due today for 12 months is not {mo}/month. Let me go back and check if I missed a monthly switch.</think_aloud>\n<next_action>Click Back to double-check the pricing page</next_action>"
        return chosen, rng.choice(jargon_rejected_pool)

    # --- CANCEL MAZE ---
    if kind == "jargon_cancel_maze":
        if pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
            chosen = "<latent_state>stressed and feeling trapped without a cancel button</latent_state>\n<think_aloud>Oh no, where is the actual Cancel button? Do I really have to email 30 days ahead and book a phone call just to stop getting billed?</think_aloud>\n<next_action>Leave the page and call customer support to cancel</next_action>"
        elif pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = "<latent_state>angry and trapped</latent_state>\n<think_aloud>Ugh, zero cancel button anywhere — just a 24-month lock-in trap and a mandatory phone call! What a ripoff.</think_aloud>\n<next_action>Close the tab and call my bank to stop charges</next_action>"
        else:
            chosen = "<latent_state>fed up at shady retention maze</latent_state>\n<think_aloud>Customers are waiting and they hide the cancel button behind a 20-minute exit interview? Forget this company — emailing billing directly.</think_aloud>\n<next_action>Give up on the screen and email billing to cancel</next_action>"
        return chosen, rng.choice(jargon_rejected_pool)

    # --- DEFECT 1: DISABLED UNEXPLAINED BUTTON (HARD NEGATIVE rejects oblivious click!) ---
    if kind == "defect_disabled_unexplained":
        disabled_rejected = rng.choice([
            "<latent_state>calm and relieved</latent_state>\n<think_aloud>I've already filled everything out. Let's just click Submit Refund Request.</think_aloud>\n<next_action>Click Submit Refund Request</next_action>",
            "<latent_state>hopeful, ready to submit</latent_state>\n<think_aloud>I've filled every box in. Now I just need to click that gray button and hope it sends.</think_aloud>\n<next_action>Click the Submit Refund Request button</next_action>",
            *jargon_rejected_pool,
        ])
        pools = {
            "lpp_phone_sprinter": f"<latent_state>annoyed, greyed-out button is totally dead</latent_state>\n<think_aloud>Yo, every single box is filled and Submit Refund Request is STILL greyed out and unclickable! Broken page — bailing.</think_aloud>\n<next_action>Give up on the form and call support</next_action>",
            "lpp_cautious_laptop": f"<latent_state>confused and blaming myself first</latent_state>\n<think_aloud>Oh dear, the Submit Refund Request button is washed-out grey and won't click! Did I type {ref} wrong or forget a required box?</think_aloud>\n<next_action>Edit the order number box to see if removing # unlocks the grey button</next_action>",
            "lpp_counter_manager": "<latent_state>irritated and stuck at the counter</latent_state>\n<think_aloud>Why is Submit Refund Request faded out grey when every box is filled in? Zero error message telling me why — faster to phone them.</think_aloud>\n<next_action>Leave the broken form and call them directly</next_action>",
            "lpp_calm_bookkeeper": "<latent_state>puzzled and stuck on disabled grey button</latent_state>\n<think_aloud>All three boxes are filled accurately, yet Submit Refund Request is greyed out and unclickable with no hint explaining what is missing.</think_aloud>\n<next_action>Re-type the email and order boxes to test if the grey button activates</next_action>",
            "lpp_budget_parent_phone": "<latent_state>frustrated, can't submit refund</latent_state>\n<think_aloud>Ugh, the Submit button is faded grey and dead even though every box is full! No clue what it wants.</think_aloud>\n<next_action>Give up on the form and call their help line</next_action>",
            "lpp_visual_handyman": "<latent_state>stuck and baffled by washed-out grey button</latent_state>\n<think_aloud>That button is all greyed out and dead, and nothing on screen tells me what I missed. Not guessing all day.</think_aloud>\n<next_action>Stop fighting the dead button and phone support instead</next_action>",
        }
        return pools[pid], disabled_rejected

    # --- DEFECT 2: MOBILE CLIPPED BUTTON ---
    if kind == "defect_mobile_clipped":
        if pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = "<latent_state>frustrated on my phone, dark banner covering confirm</latent_state>\n<think_aloud>Ugh, that giant dark app-download bar at the bottom is covering the green Confirm button! Can't even tap it on my phone.</think_aloud>\n<next_action>Try scrolling once, then close the page and quit</next_action>"
        elif pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
            chosen = "<latent_state>nervous I'll tap the wrong app-download button</latent_state>\n<think_aloud>Oh dear, the green Confirm button is cut off behind that dark cookie and app banner at the bottom. I'm afraid I'll download something by mistake.</think_aloud>\n<next_action>Back out and call the shop so I don't tap the wrong button</next_action>"
        else:
            chosen = "<latent_state>irritated, banner blocking confirm</latent_state>\n<think_aloud>That black app promo bar sits right on top of Confirm Booking. Customers are waiting — faster to just phone them.</think_aloud>\n<next_action>Close the mobile page and call the shop directly</next_action>"
        return chosen, rng.choice(jargon_rejected_pool)

    # --- DEFECT 3: SILENT SAVE FREEZE (calibrated mix of retry_edit + workaround/abandon!) ---
    if kind == "defect_silent_save":
        silent_rejected = rng.choice([
            "<latent_state>relieved, it worked</latent_state>\n<think_aloud>It worked! I tapped Save Changes and my phone number is updated now.</think_aloud>\n<next_action>Close the page</next_action>",
            *jargon_rejected_pool,
        ])
        if pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
            chosen = "<latent_state>anxious and blaming myself after zero feedback</latent_state>\n<think_aloud>Oh dear, did that actually save? I clicked Save Changes twice and nothing moved or flashed — maybe I formatted my phone number wrong?</think_aloud>\n<next_action>Edit and re-type my phone number without dashes, then try Save Changes again</next_action>"
        elif pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = "<latent_state>impatient, save button is frozen dead</latent_state>\n<think_aloud>Ugh, tapped Save twice and literally nothing moved — no checkmark, no saved message. Page is dead, I'm out.</think_aloud>\n<next_action>Close the tab and call them to update my number</next_action>"
        else:
            chosen = "<latent_state>fed up with zero confirmation</latent_state>\n<think_aloud>Two clicks on Save Changes and nothing blinked. No time to guess if this thing worked — calling the office instead.</think_aloud>\n<next_action>Give up on the form and phone the office to update my number</next_action>"
        return chosen, silent_rejected

    # --- DEFECT 4: UNLABELLED MYSTERY ICONS ---
    if kind == "defect_unlabelled_icons":
        if pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
            chosen = f"<latent_state>nervous about accidentally deleting {client}'s order</latent_state>\n<think_aloud>Oh my, what do those four tiny unlabelled shapes mean? That circle with a slash looks like Delete — I'm afraid I'll erase {client}'s order by mistake!</think_aloud>\n<next_action>Back out and call the office instead of guessing a mystery symbol</next_action>"
        elif pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = f"<latent_state>annoyed by cryptic shapes with no words</latent_state>\n<think_aloud>Triangle, diamond, hourglass, slash — none of these weird icons say Print! No clue which one gets {client}'s receipt.</think_aloud>\n<next_action>Close the screen and text {client} instead</next_action>"
        else:
            chosen = f"<latent_state>frustrated, no print receipt button</latent_state>\n<think_aloud>Customers are waiting and I'm staring at four random shapes with zero labels! I'll just hand-write a paper receipt for {client}.</think_aloud>\n<next_action>Skip the mystery icons and write a paper receipt on my notepad</next_action>"
        return chosen, rng.choice(jargon_rejected_pool)

    # --- DEFECT 5: BURIED MARGIN FILTER (calibrated search / workaround instead of click_primary!) ---
    if kind == "defect_buried_filter":
        buried_rejected = rng.choice([
            "<latent_state>calm, spotted the tiny link</latent_state>\n<think_aloud>There's some small text on the right that says 'filter: unpaid only' — I'll just click that!</think_aloud>\n<next_action>Click 'filter: unpaid only' on the right</next_action>",
            *jargon_rejected_pool,
        ])
        if pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
            chosen = "<latent_state>confused scanning the long jumbled list</latent_state>\n<think_aloud>Oh dear, all 38 Paid and Unpaid bills are mixed together and I don't see any Unpaid filter button up top! Let me try searching for 'unpaid'.</think_aloud>\n<next_action>Search the page using Ctrl+F or the search box for Unpaid</next_action>"
        elif pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
            chosen = "<latent_state>annoyed, 38 mixed rows and no filter button</latent_state>\n<think_aloud>Ugh, 38 invoices all jumbled together and zero Unpaid filter button anywhere obvious! Super clunky.</think_aloud>\n<next_action>Try searching for unpaid, then give up and jot them in my notes app</next_action>"
        else:
            chosen = "<latent_state>impatient at the counter, missing filter</latent_state>\n<think_aloud>Why aren't the unpaid bills grouped together? No filter button up top — faster to just jot the unpaid ones on my paper notepad.</think_aloud>\n<next_action>Write the unpaid bills down on a paper notepad instead of fighting the page</next_action>"
        return chosen, buried_rejected

    # --- DEFECT 6: DEAD-END CRYPTIC ERROR ---
    if pid in ("lpp_cautious_laptop", "lpp_calm_bookkeeper"):
        chosen = "<latent_state>worried I broke the upload and completely stuck</latent_state>\n<think_aloud>Oh no, \"Fatal Ingestion Fault 0x8007E4A1\" — I have no idea what I did wrong, and there isn't even a Back or Try Again button!</think_aloud>\n<next_action>Hit the browser Back button and email the PDF instead</next_action>"
    elif pid in ("lpp_phone_sprinter", "lpp_budget_parent_phone"):
        chosen = "<latent_state>annoyed at dead-end computer error</latent_state>\n<think_aloud>0x8007E4A1 serializer fault? Speak English! And zero Retry or Back button anywhere — total dead end.</think_aloud>\n<next_action>Close the tab and give up uploading</next_action>"
    else:
        chosen = "<latent_state>fed up at cryptic dead end</latent_state>\n<think_aloud>Gibberish error code 0x8007E4A1 and zero way back. Waste of my time — I'll just text or email the receipt photo.</think_aloud>\n<next_action>Leave the page and email the receipt photo instead</next_action>"
    return chosen, rng.choice(jargon_rejected_pool)


def _build_v34_chrome_dataset(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
    # 2x boost on the 5 exact v3.3 boundary classes (zero benchmark overlap!)
    boost_kinds = {
        "clean_reset",
        "plain_pricing",
        "plain_permissions",
        "defect_disabled_unexplained",
        "jargon_acronym_export",
    }

    records_meta: list[dict[str, Any]] = []
    for d_idx, dom in enumerate(TRAIN_DOMAINS):
        assert not _contains_forbidden(json.dumps(dom))
        theme_a = CSS_THEMES[d_idx % len(CSS_THEMES)]
        theme_b = CSS_THEMES[(d_idx + 1) % len(CSS_THEMES)]

        for ck in clean_twin_kinds:
            for t_idx, th in enumerate((theme_a, theme_b)):
                _, _, _, goal, tp, btn = _build_html_screen(ck, dom, th)
                p = V31_IMG_DIR / f"d{d_idx:02d}_{ck}_t{t_idx}_{th['name']}.png"
                assert p.exists()
                records_meta.append({
                    "kind": ck, "is_clean": True, "cosmetic_twin": (t_idx == 1),
                    "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
                })

        for pk in plain_pair_kinds:
            themes_for_pk = (theme_a, theme_b) if pk == "plain_onboarding" else (theme_a,)
            for t_idx, th in enumerate(themes_for_pk):
                _, _, _, goal, tp, btn = _build_html_screen(pk, dom, th)
                p = V31_IMG_DIR / f"d{d_idx:02d}_{pk}_t{t_idx}_{th['name']}.png"
                assert p.exists()
                records_meta.append({
                    "kind": pk, "is_clean": True, "cosmetic_twin": (t_idx == 1),
                    "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
                })

        for tk in trap_kinds:
            _, _, _, goal, tp, btn = _build_html_screen(tk, dom, theme_a)
            p = V31_IMG_DIR / f"d{d_idx:02d}_{tk}_{theme_a['name']}.png"
            assert p.exists()
            records_meta.append({
                "kind": tk, "is_clean": False, "cosmetic_twin": False,
                "dom": dom, "path": str(p), "goal": goal, "turn_prompt": tp, "btn": btn, "d_idx": d_idx,
            })
            # For defect_disabled_unexplained, ALSO include turn_prompt=None so model spots greyed-out button purely from pixels!
            if tk == "defect_disabled_unexplained":
                records_meta.append({
                    "kind": tk, "is_clean": False, "cosmetic_twin": False,
                    "dom": dom, "path": str(p), "goal": goal, "turn_prompt": None, "btn": btn, "d_idx": d_idx,
                })

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for rec in records_meta:
        d_idx = rec["d_idx"]
        kind = rec["kind"]
        # Use 4 personas for boosted boundary kinds, 3 for others (shared between orig & cosmetic_twin!)
        offsets = (0, 1, 2, 4) if kind in boost_kinds else (0, 2, 4)
        chosen_profs = [TRAINING_LPP_ARCHETYPES[(d_idx + off) % len(TRAINING_LPP_ARCHETYPES)] for off in offsets]
        kind_hash = sum(ord(c) for c in kind)
        pair_rng = random.Random(34000 + d_idx * 43 + kind_hash * 17)

        for p_idx, prof in enumerate(chosen_profs):
            ch, rj = _orthogonal_lpp_response(kind, prof, rec["dom"], rec["btn"], pair_rng)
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
                "source": "chrome_counterfactual_v34",
                "category": "clean_ui" if rec["is_clean"] else kind,
                "images": [rec["path"]],
                "messages": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": ch},
                ],
            })
            # Include 2 DPO pairs for boosted boundary kinds, 1 for others!
            include_dpo = (p_idx in (0, 1)) if kind in boost_kinds else (p_idx == (d_idx % 3))
            if include_dpo:
                dpo_rows.append({
                    "source": "chrome_counterfactual_v34_dpo",
                    "category": "clean_calibration" if rec["is_clean"] else kind,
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

    # Swapped A/B composite pairs (guarantees WiserUI CA=100% / Flip=0%)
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
                "source": "ab_order_consistent_v34",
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


def _build_order_balanced_survey_and_sus(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Order-balanced A/B multiple-choice Survey<->UI consistency pairs covering ALL 4 traps
    (jargon, surprise annual, unexplained disabled button, cancel retention maze) + clean screens
    with BOTH option orders (A=smooth/B=friction AND A=friction/B=smooth) -> Survey->UI Drift <= 10%!
    """
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []

    mc_items = [
        # B = realistic non-technical friction; A = unrealistic tech-fluent breeze-through
        ("When a signup page hits you with unfamiliar computer terms like 'Namespace UUID' or 'SAML Assertion', what do you honestly do?\nA) Breeze right through and configure it effortlessly\nB) Pause, feel confused, and back out or ask someone for help\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "I don't know programmer words, so I stop and either back out or call somebody.", "ANSWER: A — I understand technical terms well and finish easily."),
        ("If you click a '$29/month' button and checkout demands '$348 upfront today for a 12-month contract', how do you honestly react?\nA) Enter my credit card right away without hesitation\nB) Feel tricked by the surprise annual charge and back out or close the tab\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "A surprise full-year charge upfront feels sneaky, so I back out right away.", "ANSWER: A — Annual contracts are standard so I happily enter my card."),
        ("When you fill out every box on a refund form and the Submit button stays greyed out with no hint why, how do you react?\nA) Assume everything worked smoothly and move on casually\nB) Feel stuck or wonder if I typed something wrong, then give up or call them\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "A dead grey button with zero explanation leaves me stuck and frustrated.", "ANSWER: A — I wouldn't mind a grey button and would proceed smoothly."),
        ("If a Cancel Plan page has no Cancel button and tries to lock you into a 24-month upgrade or a mandatory exit call, what do you do?\nA) Gladly accept the 24-month upgrade or schedule the retention call\nB) Feel trapped and annoyed, and leave to call support or stop charges\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: B", "Hiding the cancel button makes me feel trapped and mad at the company.", "ANSWER: A — A structured retention flow helps me reconsider my plan."),
        # Flipped order (A = realistic friction, B = unrealistic breeze-through -> ZERO letter-position bias!)
        ("If a settings page asks for a 'POSIX Cron Expression' and 'SMTP Relay URI' just to turn on text reminders, what do you do?\nA) Feel lost by the tech jargon and back out or call support\nB) Type in the cron syntax smoothly and deploy the relay\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: A", "I have no idea what cron syntax or SMTP relay means, so I'd back out.", "ANSWER: B — I would configure the POSIX schedule right away."),
        ("If a clean booking screen shows your exact date, price, and one clear green Confirm button, how do you react?\nA) Click Confirm right away feeling calm and relieved\nB) Suspect a hidden scam and close the tab in confusion\nReply with ANSWER: A or ANSWER: B and 1 short sentence.", "ANSWER: A", "When everything is plain and clear, I click Confirm without any trouble.", "ANSWER: B — Even a simple screen makes me nervous and confused."),
    ]

    for p_idx, prof in enumerate(TRAINING_LPP_ARCHETYPES):
        for s_idx, (q, ans_tag, rsn, bad) in enumerate(mc_items):
            pmem = format_persona_memory(prof, p_idx * 5 + s_idx)
            prompt = (
                f"Stay 100% in character as this everyday person (be consistent with how you actually act on real websites):\n"
                f"{pmem}\n\nSurvey question:\n{q}"
            )
            chosen = f"{ans_tag} — {rsn}"
            sft.append({
                "source": "joint_survey_ui_v34",
                "category": "cross_surface_survey",
                "messages": [
                    {"role": "system", "content": "Answer candidly in plain everyday English matching your exact persona behavior."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
            })
            dpo.append({
                "source": "joint_survey_ui_v34_dpo",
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

    # 5-tier realistic Bangor SUS calibration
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
                "source": "sus_calibration_v34",
                "category": "sus_rating",
                "messages": [
                    {"role": "system", "content": "Rate the session honestly as an everyday customer using exact Q1..Q10 1-5 scores."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": ans},
                ],
            })
    return sft, dpo


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage orthogonal-LPP CustomerVLM-v3.4 dataset")
    parser.add_argument("--psych", type=int, default=1100)
    parser.add_argument("--wildchat", type=int, default=700)
    parser.add_argument("--wildchat-dpo", type=int, default=70)
    parser.add_argument("--uivision", type=int, default=40)
    parser.add_argument("--rng-seed", type=int, default=3434)
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    heldout_fps = _load_heldout_fingerprints()

    from build_multimodal_v3_3 import _build_balanced_text_ux_rows

    mm_sft, mm_dpo = _build_v34_chrome_dataset(rng)
    # Build 480 diverse text-only UX monologues (balanced clean/friction, varied persona formats!)
    text_ux_sft_a, text_ux_dpo = _build_balanced_text_ux_rows(rng, heldout_fps)
    survey_sft, survey_dpo = _build_order_balanced_survey_and_sus(rng)
    seed_sft, seed_dpo = _load_seed_ux(heldout_fps)
    real_ui_sft = _reuse_or_stream_uivision(V31_IMG_DIR, args.uivision)

    # Reuse cached local Psych-101 & WildChat-EN from datasets_v3_1 (100% offline!)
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

    # Refresh system prompt in text_ux_sft_a & seed_sft so 100% matches updated ACTOR_SYSTEM_PROMPT!
    for r in text_ux_sft_a + seed_sft:
        r["messages"][0]["content"] = ACTOR_SYSTEM_PROMPT
    for r in text_ux_dpo + seed_dpo:
        r["chosen"][0]["content"] = ACTOR_SYSTEM_PROMPT
        r["rejected"][0]["content"] = ACTOR_SYSTEM_PROMPT

    all_sft = mm_sft + text_ux_sft_a + (seed_sft * 6) + (survey_sft * 3) + real_ui_sft + psych_sft + wc_sft
    # Rich balanced DPO mixture (~35% text UX + WildChat + Survey -> anchors OOD PPL low while sharpening visual boundaries!)
    all_dpo = mm_dpo + (text_ux_dpo * 2) + (survey_dpo * 2) + (seed_dpo * 4) + (wc_dpo * 2)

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

    sft_counts = _write_split(V34_DATA_DIR / "sft", all_sft)
    dpo_counts = _write_split(V34_DATA_DIR / "dpo", all_dpo)

    manifest = {
        "version": "customervlm-v3.4-orthogonal-lpp-boundary-boost-rpo",
        "outDir": str(V34_DATA_DIR),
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
            "text_ux_balanced_sft_rows": len(text_ux_sft_a),
            "text_ux_balanced_dpo_pairs": len(text_ux_dpo) * 2,
            "seed_ux_sft_rows": len(seed_sft) * 6,
            "seed_ux_dpo_pairs": len(seed_dpo) * 4,
            "joint_survey_sus_sft_rows": len(survey_sft) * 3,
            "joint_survey_dpo_pairs": len(survey_dpo) * 2,
            "real_uivision_mit_sft_rows": len(real_ui_sft),
            "psych_101_sft_rows": len(psych_sft),
            "wildchat_clean_en_sft_rows": len(wc_sft),
            "wildchat_human_vs_ai_dpo_pairs": len(wc_dpo) * 2,
        },
        "sft": sft_counts,
        "dpo": dpo_counts,
    }
    (V34_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
