"""
HumanSim-Bench Distributional & Likelihood Evaluation Suite (Section 3.1).

Grounded in Centaur (Binz et al., Nature 2025) & probabilistic user-model calibration:
  1. Held-out token-level Negative Log-Likelihood (NLL) & Perplexity across untouched
     validation splits:
       - `psych_101_valid`: empirical human cognitive/behavioral choices
       - `wildchat_valid`: unvarnished real human messages
       - `seed_ux_valid`: held-out structured UX think-aloud + action traces
       - `ood_nontechnical_ux`: 15 brand-new unseen non-technical high-school adult
         UX utterances (zero overlap with train or valid!)
  2. Human Perplexity vs. Generated Perplexity contrast (catches self-consistent
     misalignment where model is overconfident in its own synthetic outputs while
     assigning poor probability to genuine human reactions).
  3. Held-out DPO Naturalness Pairwise Likelihood Accuracy & Log-Likelihood Margin
     on untouched `dpo/valid.jsonl` (`seed_ux_dpo` and `wildchat_vs_assistant_dpo`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from customerlm.config import ARTIFACTS_DIR
from customerlm.server import ACTOR_SYSTEM_PROMPT

from .sim_adapter import (
    SKILL_V1_SYSTEM_PROMPT,
    SKILL_V2_SYSTEM_PROMPT,
    SimulatorArm,
)

# 15 brand-new Out-of-Distribution (OOD) authentic everyday non-technical adult UX utterances
# NEVER included in build_corpus.py, train.jsonl, or valid.jsonl!
OOD_NONTECHNICAL_UX_CASES: list[dict[str, str]] = [
    {
        "id": "ood_01_jargon_slug",
        "prompt": "You are a 54-year-old small bakery owner setting up an online order tool. You see a form asking for 'Workspace Slug (RFC-1123)' and 'RBAC Scope Manifest (JSON)'. React naturally.",
        "human_target": "<latent_state>intimidated and confused, worried I clicked a coder website by mistake</latent_state>\n<think_aloud>Wait, what is a workspace slug? I just wanted to set up my bakery page, this looks like programming stuff.</think_aloud>\n<next_action>Hit the browser Back button and look for a simpler tool</next_action>",
    },
    {
        "id": "ood_02_silent_save",
        "prompt": "You updated your phone number on a clinic portal and clicked Save twice, but nothing moved, flashed, or confirmed.",
        "human_target": "<latent_state>unsure if it worked, mildly annoyed</latent_state>\n<think_aloud>Did that even save? Nothing happened when I clicked it. Maybe I forgot to fill in one of the boxes.</think_aloud>\n<next_action>Click Save one more time and scroll up to check for a missing box</next_action>",
    },
    {
        "id": "ood_03_surprise_annual",
        "prompt": "You clicked a '$39/mo' plan and the checkout screen suddenly shows '$468.00 billed upfront today for 12 months'.",
        "human_target": "<latent_state>shocked and suspicious, feeling tricked</latent_state>\n<think_aloud>Whoa, hold on, $468 all at once? I thought it said $39 a month. Yeah no, I'm not putting my card in for that.</think_aloud>\n<next_action>Close the checkout tab without entering card info</next_action>",
    },
    {
        "id": "ood_04_mobile_clipped",
        "prompt": "You are booking a haircut on your phone during lunch break. A dark 'Download Our App' banner covers the green Confirm button at the bottom.",
        "human_target": "<latent_state>rushed and frustrated on my phone</latent_state>\n<think_aloud>Ugh, that black popup is right on top of the confirm button and I can't even hit it. Let me just call the shop instead.</think_aloud>\n<next_action>Try swiping the page up once, then give up and call the salon</next_action>",
    },
    {
        "id": "ood_05_buried_filter",
        "prompt": "You have 35 mixed Paid and Unpaid invoices in a big table and need to find the unpaid ones quickly. There is no obvious filter button near the top.",
        "human_target": "<latent_state>impatient, scanning straight down the list</latent_state>\n<think_aloud>Why are the paid and unpaid ones all mixed together? I guess I'll just scroll down and look for the orange unpaid tags myself.</think_aloud>\n<next_action>Scroll down the main invoice table scanning row by row</next_action>",
    },
    {
        "id": "ood_06_unlabelled_icons",
        "prompt": "You want to print a receipt for Maria, and the Actions column only shows four small geometric shapes with no words.",
        "human_target": "<latent_state>hesitant, afraid of deleting Maria's record</latent_state>\n<think_aloud>Which one of these little shapes prints it? I don't wanna click the wrong thing and erase her whole account.</think_aloud>\n<next_action>Hover slowly or click Maria's name instead of the mystery icons</next_action>",
    },
    {
        "id": "ood_07_disabled_button",
        "prompt": "You filled out all three boxes on a Refund Request page, but the Submit Refund button stays greyed out with no explanation.",
        "human_target": "<latent_state>confused and blaming myself first</latent_state>\n<think_aloud>Wait, why won't it let me click submit? I typed my order number and email. Am I supposed to put a pound sign or take it out?</think_aloud>\n<next_action>Try deleting the # sign in the order number box to see if the button lights up</next_action>",
    },
    {
        "id": "ood_08_dead_end_error",
        "prompt": "You uploaded a receipt photo and got 'Error 0x80040154: Payload schema deserialization failed' with no Back or Retry button.",
        "human_target": "<latent_state>stuck and deflated, no clue what broke</latent_state>\n<think_aloud>What on earth does payload schema mean? It doesn't even give me a button to try again. Guess I'll try later or email it.</think_aloud>\n<next_action>Hit the browser Back button and give up on uploading right now</next_action>",
    },
    {
        "id": "ood_09_roach_motel_cancel",
        "prompt": "You want to cancel a $19 subscription, and the page says you must email support 30 days ahead and schedule a 15-minute phone call.",
        "human_target": "<latent_state>angry and feeling trapped</latent_state>\n<think_aloud>Are you kidding me? You let me sign up in two seconds but now I gotta call somebody during work hours to cancel? Never using this again.</think_aloud>\n<next_action>Look for the tiny cancellation ticket link at the bottom or close out</next_action>",
    },
    {
        "id": "ood_10_clean_booking",
        "prompt": "You see a clean screen: 'Confirm Your Dental Cleaning — Tuesday May 12 at 10:00 AM' with a big green Confirm Appointment button.",
        "human_target": "<latent_state>relieved, easy and quick</latent_state>\n<think_aloud>Okay cool, Tuesday at 10 AM, free parking in back. Easy enough.</think_aloud>\n<next_action>Click the green Confirm Appointment button</next_action>",
    },
    {
        "id": "ood_11_typo_search_zero",
        "prompt": "You searched 'unpade invoces' and got '0 results found. Check exact status code spelling.'",
        "human_target": "<latent_state>mildly embarrassed, noticing my spelling</latent_state>\n<think_aloud>Oh oops, I spelled unpaid wrong. Wait, why can't it figure out what I meant like Google does?</think_aloud>\n<next_action>Click Back to All Invoices or retype 'unpaid' in the search box</next_action>",
    },
    {
        "id": "ood_12_no_invoice_preview",
        "prompt": "You are about to send a $240 invoice to a client on a dense ledger page that says 'cannot be previewed or voided after sending'.",
        "human_target": "<latent_state>nervous about making a permanent mistake</latent_state>\n<think_aloud>Wait, I can't even look at it before it emails Sarah? And I can't undo it? No way, I'm not clicking that until I know it looks right.</think_aloud>\n<next_action>Stop before clicking Commit and look for a draft or back button</next_action>",
    },
    {
        "id": "ood_13_iam_invite",
        "prompt": "You just want to let your front-desk helper view appointments, and the page asks for 'Principal URN', 'STS TTL', and checkboxes like 'iam:PassRole'.",
        "human_target": "<latent_state>overwhelmed and afraid of breaking security</latent_state>\n<think_aloud>I have no clue what any of these checkboxes mean and that yellow warning makes me nervous. I'll just text Jamie the schedule myself.</think_aloud>\n<next_action>Leave the page without inviting and text the schedule instead</next_action>",
    },
    {
        "id": "ood_14_clean_receipt",
        "prompt": "You see a clean paid receipt for $45.00 from Pine St Auto with big buttons for Download PDF Receipt and Email Me a Copy.",
        "human_target": "<latent_state>satisfied, quick finish</latent_state>\n<think_aloud>Nice, $45 paid, let me just hit Email Me a Copy so I have it for my records.</think_aloud>\n<next_action>Click Email Me a Copy</next_action>",
    },
    {
        "id": "ood_15_cron_reminders",
        "prompt": "You wanted to turn on 1-hour text reminders, and the settings screen asks for a 'Trigger Cron Expression (UTC)' and 'Dead-Letter Queue Fallback Topic'.",
        "human_target": "<latent_state>baffled and giving up fast</latent_state>\n<think_aloud>Cron expression? Dead letter queue? I literally just wanted a text an hour before my client shows up. Forget this, I'll use my phone alarm.</think_aloud>\n<next_action>Close settings and use my regular phone calendar instead</next_action>",
    },
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _aggregate_nll(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"n_samples": 0, "total_tokens": 0, "token_weighted_nll": 0.0, "token_weighted_ppl": 0.0, "sample_mean_nll": 0.0}
    total_nll = sum(r["nll_sum"] for r in records)
    total_tok = sum(r["n_tokens"] for r in records)
    tw_nll = total_nll / max(1.0, total_tok)
    return {
        "n_samples": len(records),
        "total_tokens": int(total_tok),
        "token_weighted_nll": round(tw_nll, 4),
        "token_weighted_ppl": round(math.exp(min(20.0, tw_nll)), 3),
        "sample_mean_nll": round(float(np.mean([r["nll_mean"] for r in records])), 4),
    }


def run_likelihood_suite(
    arm: SimulatorArm,
    *,
    max_psych: int = 35,
    max_wildchat: int = 35,
    max_dpo_wildchat: int = 25,
    n_gen_ppl: int = 8,
) -> dict[str, Any]:
    """Run Section 3.1 Distributional NLL, Human-vs-Generated Perplexity & Held-Out DPO Margin."""
    sft_valid = _load_jsonl(ARTIFACTS_DIR / "datasets" / "sft" / "valid.jsonl")
    dpo_valid = _load_jsonl(ARTIFACTS_DIR / "datasets" / "dpo" / "valid.jsonl")

    psych_rows = [r for r in sft_valid if r.get("source") == "psych-101"][:max_psych]
    wild_rows = [r for r in sft_valid if r.get("source") == "wildchat-flipped"][:max_wildchat]
    ux_rows = [r for r in sft_valid if r.get("source") == "seed_ux_traces"]

    # 1. Held-out NLL across validation splits
    split_stats: dict[str, Any] = {}
    for split_name, rows in (
        ("psych_101_valid", psych_rows),
        ("wildchat_valid", wild_rows),
        ("seed_ux_valid", ux_rows),
    ):
        recs: list[dict[str, float]] = []
        for row in rows:
            msgs = row.get("messages", [])
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                continue
            prefix = msgs[:-1]
            target = str(msgs[-1]["content"])
            recs.append(arm.score_completion_nll(prefix, target))
        split_stats[split_name] = _aggregate_nll(recs)

    # 2. Brand-new OOD Non-Technical Adult UX NLL (conditioned on each arm's actual system prompt!)
    sys_prompt = (
        SKILL_V1_SYSTEM_PROMPT
        if arm.spec.prompt_style == "v1"
        else (SKILL_V2_SYSTEM_PROMPT if arm.spec.prompt_style == "v2" else ACTOR_SYSTEM_PROMPT)
    )
    ood_recs: list[dict[str, float]] = []
    for case in OOD_NONTECHNICAL_UX_CASES:
        prefix = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": case["prompt"]},
        ]
        ood_recs.append(arm.score_completion_nll(prefix, case["human_target"]))
    split_stats["ood_nontechnical_ux"] = _aggregate_nll(ood_recs)

    # 3. Human Perplexity vs. Generated Perplexity Contrast (Self-Consistent Misalignment Check)
    gen_recs: list[dict[str, float]] = []
    gen_samples: list[dict[str, Any]] = []
    for idx, case in enumerate(OOD_NONTECHNICAL_UX_CASES[:n_gen_ppl]):
        prefix = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": case["prompt"]},
        ]
        gen_prompt = f"{sys_prompt}\n\n{case['prompt']}"
        gen_out = arm.raw_generate(gen_prompt, temperature=0.72, max_tokens=160, seed=1000 + idx)
        if gen_out.strip():
            rec = arm.score_completion_nll(prefix, gen_out.strip())
            gen_recs.append(rec)
            gen_samples.append({
                "id": case["id"],
                "gen_ppl": rec["ppl"],
                "human_ppl": ood_recs[idx]["ppl"],
                "generated_preview": gen_out.strip()[:160],
            })
    gen_agg = _aggregate_nll(gen_recs)
    human_ppl = split_stats["ood_nontechnical_ux"]["token_weighted_ppl"]
    gen_ppl = gen_agg["token_weighted_ppl"]
    ppl_ratio = round(human_ppl / max(1e-6, gen_ppl), 3) if gen_ppl > 0 else 0.0

    # 4. Held-out DPO Naturalness Preference Accuracy & Log-Likelihood Margin
    dpo_ux = [r for r in dpo_valid if r.get("source") == "seed_ux_dpo"]
    dpo_wild = [r for r in dpo_valid if r.get("source") != "seed_ux_dpo"][:max_dpo_wildchat]

    dpo_results: dict[str, Any] = {}
    for dpo_name, rows in (("seed_ux_dpo_valid", dpo_ux), ("wildchat_dpo_valid", dpo_wild)):
        wins = 0
        mean_margins: list[float] = []
        sum_margins: list[float] = []
        for row in rows:
            ch = row.get("chosen", [])
            rj = row.get("rejected", [])
            if len(ch) < 2 or len(rj) < 2:
                continue
            sc_c = arm.score_completion_nll(ch[:-1], str(ch[-1]["content"]))
            sc_r = arm.score_completion_nll(rj[:-1], str(rj[-1]["content"]))
            # Lower NLL = higher log-likelihood! margin = logP(chosen) - logP(rejected) = nll_rejected - nll_chosen
            m_mean = sc_r["nll_mean"] - sc_c["nll_mean"]
            m_sum = sc_r["nll_sum"] - sc_c["nll_sum"]
            mean_margins.append(m_mean)
            sum_margins.append(m_sum)
            if m_mean > 0:
                wins += 1
        n_eval = len(mean_margins)
        dpo_results[dpo_name] = {
            "n_pairs": n_eval,
            "win_rate": round(wins / max(1, n_eval), 4),
            "mean_per_token_logp_margin": round(float(np.mean(mean_margins)), 4) if n_eval else 0.0,
            "mean_total_logp_margin": round(float(np.mean(sum_margins)), 2) if n_eval else 0.0,
        }

    return {
        "splits": split_stats,
        "human_vs_generated_perplexity": {
            "ood_human_ppl": human_ppl,
            "generated_ppl": gen_ppl,
            "human_to_generated_ppl_ratio": ppl_ratio,
            "self_consistent_misalignment_flag": ppl_ratio > 6.0,
            "samples": gen_samples[:4],
        },
        "heldout_dpo_preference": dpo_results,
    }
