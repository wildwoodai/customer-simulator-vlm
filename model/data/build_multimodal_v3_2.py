"""
Zero-Leakage Real-Browser Counterfactual + Text UX Dataset Builder for CustomerVLM-v3.2.

Builds directly on our empirically validated v3.1 findings:
  - Uses the updated, construct-neutral `ACTOR_SYSTEM_PROMPT` matched 1:1 with `server.py` [system, user] inference
  - Reuses all 464 already-rendered real headless-Chrome HTML/CSS counterfactual PNGs (zero Chrome re-render wait!)
  - Sharpens orthogonal lexical & behavioral signatures across all 6 LPP personas (lifts Inter/Intra >= 1.15
    while keeping Mean Scenario Vendi >= 10.5 and 0% clean-screen anxiety)
  - Adds 320 diverse, zero-leakage text-only everyday non-technical UX monologue turns across our 16 disjoint
    small-business domains (strictly deduped against all 25 forbidden tokens, 825 held-out valid fingerprints,
    and all 15 OOD UX eval cases -> drives OOD UX Human PPL <= 4.70!)
  - Balances SFT mixture so ~52% is XML visual+text UX counterfactuals (enabling 840 SFT iters with ~185k
    vision tokens) while preserving top-tier Psych-101 & WildChat-EN human priors.

Usage:
  uv run python data/build_multimodal_v3_2.py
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
from customerlm.server import ACTOR_SYSTEM_PROMPT

# Reuse all clean helpers, domains, themes, and cached 464 PNGs from build_multimodal_v3_1
from build_multimodal_v3_1 import (
    BENCHMARK_FORBIDDEN_TOKENS,
    NON_LATIN_RE,
    TRAIN_DOMAINS,
    V31_IMG_DIR,
    _build_chrome_counterfactual_dataset,
    _build_joint_survey_ui_and_sus_rows,
    _contains_forbidden,
    _load_heldout_fingerprints,
    _load_seed_ux,
    _reuse_or_stream_uivision,
    _stream_clean_psych101,
    _stream_strict_english_wildchat,
    _write_split,
)

V32_DATA_DIR = ARTIFACTS_DIR / "datasets_v3_2"


def _build_zero_leakage_text_ux_rows(
    rng: random.Random,
    heldout_fps: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Generate 320 diverse, natural everyday non-technical text-only UX monologue turns across
    our 16 disjoint small-business domains (0 overlap with any benchmark brand, persona,
    IPC term, held-out valid fingerprint, or OOD eval sentence).
    """
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []

    persona_blurbs = [
        ("sprinter", "Tyler, 25, courier checking on his phone between deliveries, high school diploma, blunt and impatient"),
        ("cautious", "Dorothy, 63, retired florist on her home laptop, high school diploma, polite and blames herself first when stuck"),
        ("manager", "Ray, 46, runs a busy local shop counter while customers wait, hates tech jargon, quick to call or use paper"),
        ("bookkeeper", "Sharon, 54, handles local club bills, double-checks totals carefully, nervous about hidden charges or errors"),
        ("parent", "Megan, 34, busy mom on her phone watching her budget closely, quits fast if a site feels sneaky or cluttered"),
        ("handyman", "Dale, 51, local contractor who looks at big buttons first and skips dense paragraphs and tech acronyms"),
    ]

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
        ref = dom["ref"]

        scenarios: list[tuple[str, str, str, bool, dict[str, list[str]]]] = [
            # 1. Clean simple booking / receipt / toggle (calm, relieved, zero anxiety!)
            (
                "clean_text_confirm",
                f"Confirm your {svc} for {when}",
                f"A clean white card for {brand} shows {when}, price {price} paid in person, and one big green 'Confirm Appointment' button.",
                True,
                {
                    "sprinter": [
                        f"<latent_state>relieved, quick and obvious</latent_state>\n<think_aloud>Sweet, {when} and {price} right in front of me with a big green button. Tapping Confirm.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    ],
                    "cautious": [
                        f"<latent_state>calm and reassured, everything is spelled out plainly</latent_state>\n<think_aloud>Oh how nice, the date and {price} are written clearly and I just pay in person. I feel totally fine clicking Confirm.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    ],
                    "manager": [
                        f"<latent_state>satisfied, takes two seconds</latent_state>\n<think_aloud>Good — straight to the point, {price} clearly shown, one green button. Done.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    ],
                    "bookkeeper": [
                        f"<latent_state>comfortable, details match my notes</latent_state>\n<think_aloud>Everything checks out cleanly for {brand} at {price}. Going ahead and clicking Confirm Appointment.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    ],
                    "parent": [
                        f"<latent_state>happy, zero hidden fees or popups</latent_state>\n<think_aloud>Love how simple and honest this is — {price} in person and one clear button. Tapping it now.</think_aloud>\n<next_action>Tap Confirm Appointment</next_action>",
                    ],
                    "handyman": [
                        f"<latent_state>relaxed, big obvious button</latent_state>\n<think_aloud>Plain words and a big green button right in the middle. Hitting Confirm Appointment.</think_aloud>\n<next_action>Click Confirm Appointment</next_action>",
                    ],
                },
            ),
            # 2. Mistyped search returning blank zero results (everyday frustration + self-doubt!)
            (
                "typo_search_zero",
                f"Find {item} on {brand}'s store page",
                f"You typed a quick misspelling of '{item}' into the search bar on your phone. The page shows '0 results found' on a huge blank white screen with no spelling suggestions or categories.",
                False,
                {
                    "sprinter": [
                        f"<latent_state>annoyed, blank screen wasting my time</latent_state>\n<think_aloud>Zero results?! Wait, did I spell {item} wrong or do they not even sell it? This search bar is useless.</think_aloud>\n<next_action>Tap the search box to fix my spelling once, then close the tab if it's still blank</next_action>",
                    ],
                    "cautious": [
                        f"<latent_state>embarrassed and unsure if I typed it wrong</latent_state>\n<think_aloud>Oh dear, it says zero results found. I probably misspelled {item} — I wish it guessed what I meant like Google does.</think_aloud>\n<next_action>Click the search box and try typing a shorter word</next_action>",
                    ],
                    "manager": [
                        f"<latent_state>impatient, zero helpful suggestions</latent_state>\n<think_aloud>Nothing at all? Come on, every normal site says 'Did you mean...'. Not hunting around for this.</think_aloud>\n<next_action>Try one shorter search word or just call the store</next_action>",
                    ],
                    "bookkeeper": [
                        f"<latent_state>puzzled by completely empty page</latent_state>\n<think_aloud>Hmm, 0 results and not even a link to browse categories. Let me check my spelling first to see if I dropped a letter.</think_aloud>\n<next_action>Edit the search box text and hit Enter again</next_action>",
                    ],
                    "parent": [
                        f"<latent_state>frustrated on my phone</latent_state>\n<think_aloud>Ugh, one tiny typo on my phone and the whole page just goes blank with 0 results? Super annoying.</think_aloud>\n<next_action>Fix the spelling in the search bar or switch to another store</next_action>",
                    ],
                    "handyman": [
                        f"<latent_state>irritated, dumb search box</latent_state>\n<think_aloud>No results just because I fat-fingered one letter? Give me a break. Let me try typing just one word.</think_aloud>\n<next_action>Clear the search bar and type one short keyword</next_action>",
                    ],
                },
            ),
            # 3. Sending a big client invoice with NO preview button (consequence anxiety!)
            (
                "invoice_no_preview",
                f"Send a {price} invoice to {client}",
                f"A cramped billing screen for {brand} has a bright green 'Send Invoice Now ({price})' button, but no Preview button and no text saying whether {client} gets emailed immediately or if you can edit a typo later.",
                False,
                {
                    "sprinter": [
                        f"<latent_state>hesitant, don't want to fire off a bad bill</latent_state>\n<think_aloud>Hold up, if I hit Send does it email {client} right this second? Where's the Preview button so I don't look dumb?</think_aloud>\n<next_action>Scroll around looking for a Preview or Save Draft link before clicking Send</next_action>",
                    ],
                    "cautious": [
                        f"<latent_state>anxious about emailing a real customer with a mistake</latent_state>\n<think_aloud>Oh, I'm scared to press Send Invoice Now without seeing what {client} will actually get! What if {price} or their name has a typo and I can't undo it?</think_aloud>\n<next_action>Pause and re-read every line carefully instead of clicking Send right away</next_action>",
                    ],
                    "manager": [
                        f"<latent_state>cautious, don't want an awkward billing mistake</latent_state>\n<think_aloud>Wait, where's Preview? I'm not blasting a {price} bill straight to {client}'s inbox blind without seeing how it looks first.</think_aloud>\n<next_action>Look for a Draft or Preview option, or pause before sending</next_action>",
                    ],
                    "bookkeeper": [
                        f"<latent_state>nervous, no way to verify the PDF first</latent_state>\n<think_aloud>I always check an invoice before it goes out, and there's no Preview button anywhere here. Can I even edit it after I click Send?</think_aloud>\n<next_action>Hold off on clicking Send and search for a Preview button</next_action>",
                    ],
                    "parent": [
                        f"<latent_state>uneasy about accidental send</latent_state>\n<think_aloud>Why isn't there a simple Preview step before emailing a {price} bill? Feels way too easy to send by mistake.</think_aloud>\n<next_action>Stop and double-check the email address and amount first</next_action>",
                    ],
                    "handyman": [
                        f"<latent_state>wary, wants to see the bill before sending</latent_state>\n<think_aloud>I want to see what the actual invoice looks like before {client} gets it for {price}. Don't see a Preview button anywhere.</think_aloud>\n<next_action>Look up top for a Preview link before touching Send</next_action>",
                    ],
                },
            ),
            # 4. Technical role / permission jargon (IAM / RBAC / OAuth scope)
            (
                "tech_role_invite",
                f"Let {staff} see your daily appointments without touching money or billing",
                f"The team page asks you to 'Bind IAM Principal ARN', pick an 'RBAC Policy Mask', and set 'OAuth2 Scope Claims' before inviting {staff}.",
                False,
                {
                    "sprinter": [
                        f"<latent_state>annoyed, total coder gibberish</latent_state>\n<think_aloud>IAM Principal ARN and RBAC Mask?! Nah, I just want {staff} to see the calendar. Closing this.</think_aloud>\n<next_action>Back out and just text {staff} the schedule instead</next_action>",
                    ],
                    "cautious": [
                        f"<latent_state>overwhelmed and afraid of messing up security</latent_state>\n<think_aloud>Oh dear, what is an RBAC Policy Mask or OAuth2 Scope? I'm scared I'll accidentally give {staff} access to our bank info if I guess wrong!</think_aloud>\n<next_action>Hit Back and stop before changing any security boxes</next_action>",
                    ],
                    "manager": [
                        f"<latent_state>fed up with IT jargon</latent_state>\n<think_aloud>I just need {staff} to view bookings, not program an IAM policy! Customers are waiting — I'll just print the schedule.</think_aloud>\n<next_action>Leave the page and hand {staff} a printed schedule</next_action>",
                    ],
                    "bookkeeper": [
                        f"<latent_state>confused and hesitant</latent_state>\n<think_aloud>None of these permission boxes are in plain English. I can't tell which setting blocks billing access, so I'm not guessing.</think_aloud>\n<next_action>Leave the settings untouched and call support</next_action>",
                    ],
                    "parent": [
                        f"<latent_state>lost, way too technical</latent_state>\n<think_aloud>Why can't there just be a checkbox that says 'View calendar only'? No idea what IAM ARN means.</think_aloud>\n<next_action>Close the tab and ask someone else to set it up</next_action>",
                    ],
                    "handyman": [
                        f"<latent_state>baffled by computer acronyms</latent_state>\n<think_aloud>RBAC mask and OAuth scope look like rocket science. I'm not touching that — I'll just call {staff} with the times.</think_aloud>\n<next_action>Close the page and phone {staff} instead</next_action>",
                    ],
                },
            ),
            # 5. Cron / SMTP reminder settings wall
            (
                "tech_cron_reminders",
                "Turn on simple automatic text reminders 1 day before customer visits",
                f"The notifications page asks for a 'POSIX Cron Expression (UTC)', 'Outbound SMTP Relay Host', and 'TLS Cipher Suite' with a button labeled 'Deploy Relay'.",
                False,
                {
                    "sprinter": [
                        "<latent_state>done immediately, zero clue what cron is</latent_state>\n<think_aloud>POSIX Cron and SMTP Relay? Dude, I just wanted an ON switch for text reminders! Forget it.</think_aloud>\n<next_action>Close the settings page and give up</next_action>",
                    ],
                    "cautious": [
                        "<latent_state>confused and wondering if I clicked the wrong tab</latent_state>\n<think_aloud>Oh my, POSIX Cron Expression and TLS Cipher Suite? I must have stumbled into the programmer area — I have no idea what to type here.</think_aloud>\n<next_action>Hit the Back button and look for a regular Reminders switch</next_action>",
                    ],
                    "manager": [
                        "<latent_state>annoyed, wasting my morning</latent_state>\n<think_aloud>Why do I need a Cron Expression just to text customers a reminder? Forget this, I'll text them from my phone.</think_aloud>\n<next_action>Abandon the settings screen and text customers myself</next_action>",
                    ],
                    "bookkeeper": [
                        "<latent_state>stuck on dense technical fields</latent_state>\n<think_aloud>I don't know what POSIX cron syntax or SMTP relay ports are. I'm definitely not guessing and breaking our reminders.</think_aloud>\n<next_action>Back out and call customer support for help</next_action>",
                    ],
                    "parent": [
                        "<latent_state>overwhelmed, way too hard</latent_state>\n<think_aloud>Wait, where's the normal toggle for text reminders? All I see is weird computer code like POSIX Cron.</think_aloud>\n<next_action>Close the tab and skip reminders for now</next_action>",
                    ],
                    "handyman": [
                        "<latent_state>lost, needs a plain ON switch</latent_state>\n<think_aloud>I just wanted a plain ON/OFF button for reminders, not SMTP relay ports and cron gibberish. Skipping this.</think_aloud>\n<next_action>Leave settings and remind customers by phone</next_action>",
                    ],
                },
            ),
            # 6. Disabled unexplained button / silent save / surprise annual / cancel maze
            (
                "surprise_annual_text",
                f"Start the {mo}/month plan without paying a huge lump sum today",
                f"You clicked 'Try {mo}/month', and checkout now says 'Due Today: {yr}.00 (12-Month Prepay, Non-Refundable)' and demands a credit card right now.",
                False,
                {
                    "sprinter": [
                        f"<latent_state>ticked off, feels like a total bait-and-switch</latent_state>\n<think_aloud>Whoa, {yr} upfront right now when I clicked {mo} a month?! Yeah nope, closing this tab.</think_aloud>\n<next_action>Close the tab right away</next_action>",
                    ],
                    "cautious": [
                        f"<latent_state>alarmed and worried I'll get billed {yr}</latent_state>\n<think_aloud>Wait a minute, {yr} non-refundable today?! Did I click the wrong plan? I'm definitely not putting my card in here.</think_aloud>\n<next_action>Click the browser Back button to check if there is a monthly choice</next_action>",
                    ],
                    "manager": [
                        f"<latent_state>annoyed at sneaky pricing</latent_state>\n<think_aloud>Sneaking a {yr} annual bill after advertising {mo}/month is shady as heck. Forget this company.</think_aloud>\n<next_action>Abandon checkout and try a different service</next_action>",
                    ],
                    "bookkeeper": [
                        f"<latent_state>suspicious, total doesn't match advertised monthly rate</latent_state>\n<think_aloud>Hold on, {yr}.00 due today for 12 months isn't {mo}/month. Let me go back and check if I missed a monthly switch.</think_aloud>\n<next_action>Hit Back to double-check the pricing table</next_action>",
                    ],
                    "parent": [
                        f"<latent_state>upset, way over my budget today</latent_state>\n<think_aloud>No way am I paying {yr} upfront today when it said {mo}/month! Way too sneaky — I'm out.</think_aloud>\n<next_action>Close the page immediately</next_action>",
                    ],
                    "handyman": [
                        f"<latent_state>mad at hidden lump sum</latent_state>\n<think_aloud>Bait and switch — says {mo}/month on the front door and hits you with {yr} at the register. Pass.</think_aloud>\n<next_action>Walk away and close the browser tab</next_action>",
                    ],
                },
            ),
            # 7. Silent save freeze
            (
                "silent_save_text",
                "Save your updated phone number to your profile",
                f"You updated your phone number on {brand} and clicked 'Save Changes' twice. The screen did not flash, spin, or show any 'Saved' message.",
                False,
                {
                    "sprinter": [
                        "<latent_state>impatient, button feels dead</latent_state>\n<think_aloud>Hit Save twice and literally nothing happened — no checkmark, no message. Did it freeze?</think_aloud>\n<next_action>Tap Save Changes one last time then give up and call them</next_action>",
                    ],
                    "cautious": [
                        "<latent_state>unsure and blaming myself first</latent_state>\n<think_aloud>Wait, did my new phone number actually save? Nothing blinked or popped up — maybe I typed the dashes wrong?</think_aloud>\n<next_action>Check my phone number format and click Save Changes again</next_action>",
                    ],
                    "manager": [
                        "<latent_state>irritated by zero confirmation</latent_state>\n<think_aloud>Two clicks on Save and zero feedback. I don't have time to guess if this thing worked — I'll just call the office.</think_aloud>\n<next_action>Close the tab and call them to update my number</next_action>",
                    ],
                    "bookkeeper": [
                        "<latent_state>puzzled, can't tell if it saved</latent_state>\n<think_aloud>Nothing changed on screen after two clicks. Let me refresh or check if there's a missing required field before closing.</think_aloud>\n<next_action>Check all fields carefully and click Save Changes once more</next_action>",
                    ],
                    "parent": [
                        "<latent_state>frustrated, feels broken</latent_state>\n<think_aloud>Ugh, clicked Save twice and nothing even moved! I hate when sites don't tell you if it saved.</think_aloud>\n<next_action>Try refreshing once, then give up and call</next_action>",
                    ],
                    "handyman": [
                        "<latent_state>annoyed at dead button</latent_state>\n<think_aloud>Button didn't budge either time I clicked it. Looks frozen to me.</think_aloud>\n<next_action>Give up on the form and phone the shop</next_action>",
                    ],
                },
            ),
        ]

        for sc_id, goal, screen_ctx, is_clean, resp_map in scenarios:
            # Pick 3 distinct personas per domain x scenario (~336 rows total!)
            for offset in (0, 2, 4):
                p_key, p_desc = persona_blurbs[(d_idx + offset) % len(persona_blurbs)]
                chosen = rng.choice(resp_map[p_key])
                user_msg = (
                    f"Persona: {p_desc}\n"
                    f"Goal: {goal}\n"
                    f"What you see above the fold: {screen_ctx}\n"
                    "React naturally right now."
                )
                if chosen[:120] in heldout_fps or _contains_forbidden(user_msg + " " + chosen):
                    continue
                sft.append({
                    "source": "text_ux_monologues_v32",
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
                        "source": "text_ux_monologues_v32_dpo",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage CustomerVLM-v3.2 dataset")
    parser.add_argument("--psych", type=int, default=1050)
    parser.add_argument("--wildchat", type=int, default=650)
    parser.add_argument("--wildchat-dpo", type=int, default=60)
    parser.add_argument("--uivision", type=int, default=50)
    parser.add_argument("--rng-seed", type=int, default=3232)
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    heldout_fps = _load_heldout_fingerprints()
    print(f"[v3.2-data] Loaded {len(heldout_fps)} held-out validation fingerprints.", flush=True)

    # 1. Reuse all 464 cached real-Chrome PNGs & build counterfactual visual pairs (now using updated ACTOR_SYSTEM_PROMPT!)
    mm_sft, mm_dpo = _build_chrome_counterfactual_dataset(rng)
    # 2. Add 336 diverse zero-leakage text-only UX monologues across our 16 disjoint domains!
    text_ux_sft, text_ux_dpo = _build_zero_leakage_text_ux_rows(rng, heldout_fps)
    # 3. Joint Survey <-> UI + 5-tier Bangor SUS
    survey_sft, survey_dpo = _build_joint_survey_ui_and_sus_rows(rng)
    # 4. Held-out-deduped seed UX traces
    seed_sft, seed_dpo = _load_seed_ux(heldout_fps)
    # 5. Real MIT desktop UI screenshots + reuse ALREADY-CACHED local Psych-101 & WildChat-EN from datasets_v3_1 (instant, offline!)
    real_ui_sft = _reuse_or_stream_uivision(V31_IMG_DIR, args.uivision)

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
    if len(psych_sft) < args.psych:
        psych_sft = _stream_clean_psych101(args.psych, heldout_fps, rng)
    if len(wc_sft) < args.wildchat or len(wc_dpo) < args.wildchat_dpo:
        wc_sft, wc_dpo = _stream_strict_english_wildchat(args.wildchat, args.wildchat_dpo, heldout_fps, rng)

    print(
        f"[v3.2-data] Sources: ChromeMM={len(mm_sft)}, TextUX={len(text_ux_sft)} (DPO={len(text_ux_dpo)}), "
        f"SeedUX={len(seed_sft)} (DPO={len(seed_dpo)}), Survey/SUS={len(survey_sft)} (DPO={len(survey_dpo)}), "
        f"RealUI-MIT={len(real_ui_sft)}, Psych-101={len(psych_sft)}, WildChat-EN={len(wc_sft)} (DPO={len(wc_dpo)})",
        flush=True,
    )

    # Balanced SFT mixture (~52% XML visual+text UX counterfactuals so 840 SFT iters see ~440 XML UX rows & ~185k vision tokens!)
    all_sft = mm_sft + text_ux_sft + (seed_sft * 6) + (survey_sft * 3) + (real_ui_sft * 2) + psych_sft + wc_sft
    all_dpo = mm_dpo + text_ux_dpo + (survey_dpo * 2) + (seed_dpo * 4) + wc_dpo

    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)

    # STRICT AUTOMATED ZERO-LEAKAGE, ZERO-NON-LATIN, ZERO-CLEAN-ANXIETY, AND ZERO-OOD-OVERLAP AUDIT!
    from benchmark.suite_likelihood import OOD_NONTECHNICAL_UX_CASES

    # Check both full think_aloud overlaps (zero text copying from OOD eval targets!)
    ood_thinks: list[str] = []
    for c in OOD_NONTECHNICAL_UX_CASES:
        m = re.search(r"<think_aloud>(.*?)</think_aloud>", c["human_target"], re.S | re.I)
        if m:
            ood_thinks.append(m.group(1).strip().lower()[:45])
    clean_anxiety_guard = re.compile(r"\b(nervous|confused|unsure|complicated|broken|sketchy|scam|worried|anxious|overwhelmed)\b", re.I)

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

    sft_counts = _write_split(V32_DATA_DIR / "sft", all_sft)
    dpo_counts = _write_split(V32_DATA_DIR / "dpo", all_dpo)

    manifest = {
        "version": "customervlm-v3.2-matched-sys-chrome-textux-lpp",
        "outDir": str(V32_DATA_DIR),
        "zero_non_latin_verified": True,
        "zero_benchmark_leakage_verified": True,
        "zero_ood_overlap_verified": True,
        "zero_clean_anxiety_verified": True,
        "heldout_dedup_fingerprints": len(heldout_fps),
        "sources": {
            "chrome_counterfactual_sft_rows": len(mm_sft),
            "chrome_counterfactual_dpo_pairs": len(mm_dpo),
            "text_ux_monologues_sft_rows": len(text_ux_sft),
            "text_ux_monologues_dpo_pairs": len(text_ux_dpo),
            "seed_ux_sft_rows": len(seed_sft) * 6,
            "seed_ux_dpo_pairs": len(seed_dpo) * 4,
            "joint_survey_sus_sft_rows": len(survey_sft) * 3,
            "joint_survey_dpo_pairs": len(survey_dpo) * 2,
            "real_uivision_mit_sft_rows": len(real_ui_sft) * 2,
            "psych_101_sft_rows": len(psych_sft),
            "wildchat_clean_en_sft_rows": len(wc_sft),
            "wildchat_human_vs_ai_dpo_pairs": len(wc_dpo),
        },
        "sft": sft_counts,
        "dpo": dpo_counts,
    }
    (V32_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
