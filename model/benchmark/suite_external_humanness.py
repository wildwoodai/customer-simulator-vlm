"""
HumanSim-Bench v1.3 — External Real-Human Humanness Anchor Suite (Zero Circular LLM Judge).

Dynamically streams deterministic, held-out real-human evaluation slices from 3 ungated
Hugging Face benchmarks (cached locally by huggingface_hub; zero redistribution of
third-party rows inside our MIT repository):

  1. Population Distribution Fidelity (`pitehu/SimBench`, SimBenchPop.csv):
     30 stratified items across 5 real human studies (Choices13k, OpinionQA, MoralMachine,
     OSPsychBig5, ChaosNLI; N = 16..2,408 real human respondents per item).
     Measures exact next-token option probabilities vs. empirical human proportions:
       - TV Alignment (1 - mean Total Variation distance; 1.0 = exact population match)
       - Jensen-Shannon Distance (0.0 = exact match)
       - Entropy Ratio H(P_sim) / H(P_human) (catches mode-collapsed simulators < 0.20!)

  2. Bounded-Rationality Prospect Theory Framing (`katsumasay/cog-bias-bench`, CC-BY-4.0):
     20 paired equal-Expected-Value Gain vs. Loss financial dilemmas (40 prompts, A/B order
     counterbalanced 50/50 so position bias cancels to 0.000).
     Measures Kahneman & Tversky Reflection Effect:
       Delta = P(Certain | Gain Frame) - P(Certain | Loss Frame)
     Real humans are risk-averse in gains and risk-seeking in losses (Delta > 0).

  3. External Real-Human User Speech Perplexity (`Salesforce/RealUserSim`, ODC-BY):
     24 real multi-turn human user utterances across e-commerce & travel/hospitality tasks
     (100% disjoint from WildChat, Psych-101, and HumanSim-Bench UI fixtures).
     Measures exact token-weighted cross-entropy NLL & Perplexity masked strictly onto
     real human user turns.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import random
import re
from collections import defaultdict
from typing import Any

SIMBENCH_REPO = "pitehu/SimBench"
SIMBENCH_FILE = "SimBenchPop.csv"
SIMBENCH_TARGET_DATASETS = ("Choices13k", "OpinionQA", "MoralMachine", "OSPsychBig5", "ChaosNLI")

COGBIAS_REPO = "katsumasay/cog-bias-bench"
COGBIAS_FINANCIAL_FILE = "financial_tasks.jsonl"

REALUSERSIM_REPO = "Salesforce/RealUserSim"
REALUSERSIM_FILES = (
    "evaluation/test_sets/ecommerce.jsonl",
    "evaluation/test_sets/travel_hospitality.jsonl",
)


def _normalize_dist(dist: dict[str, float], keys: list[str]) -> list[float]:
    raw = [max(0.0, float(dist.get(k, 0.0))) for k in keys]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / max(1, len(keys))] * len(keys)
    return [v / total for v in raw]


def total_variation_distance(p: list[float], q: list[float]) -> float:
    """Exact Total Variation distance TV(p, q) = 0.5 * sum(|p_i - q_i|) in [0, 1]."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def jensen_shannon_distance(p: list[float], q: list[float]) -> float:
    """Exact sqrt(Jensen-Shannon divergence) using base-2 log, bounded in [0, 1]."""
    m = [0.5 * (a + b) for a, b in zip(p, q)]

    def _kl(u: list[float], v: list[float]) -> float:
        s = 0.0
        for a, b in zip(u, v):
            if a > 1e-12 and b > 1e-12:
                s += a * math.log2(a / b)
        return s

    jsd = max(0.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m))
    return min(1.0, math.sqrt(jsd))


def shannon_entropy(p: list[float]) -> float:
    """Shannon entropy H(p) in bits."""
    return -sum(a * math.log2(a) for a in p if a > 1e-12)


def compute_simbench_metrics(item_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate SimBench population distribution metrics across items & datasets."""
    if not item_results:
        return {
            "item_count": 0,
            "tv_alignment": 0.0,
            "mean_tv_distance": 1.0,
            "mean_js_distance": 1.0,
            "entropy_ratio": 0.0,
            "mean_sim_entropy_bits": 0.0,
            "mean_human_entropy_bits": 0.0,
            "top1_human_modal_match_rate": 0.0,
            "by_dataset": {},
        }

    tvs: list[float] = []
    jss: list[float] = []
    h_sims: list[float] = []
    h_hums: list[float] = []
    modal_hits = 0
    by_ds: dict[str, list[dict[str, float]]] = defaultdict(list)

    for row in item_results:
        keys = row["options"]
        p_sim = _normalize_dist(row["sim_probs"], keys)
        p_hum = _normalize_dist(row["human_probs"], keys)
        tv = total_variation_distance(p_sim, p_hum)
        js = jensen_shannon_distance(p_sim, p_hum)
        hs = shannon_entropy(p_sim)
        hh = shannon_entropy(p_hum)
        top_sim = keys[max(range(len(keys)), key=lambda i: p_sim[i])]
        top_hum = keys[max(range(len(keys)), key=lambda i: p_hum[i])]
        hit = 1.0 if top_sim == top_hum else 0.0
        modal_hits += int(hit)
        tvs.append(tv)
        jss.append(js)
        h_sims.append(hs)
        h_hums.append(hh)
        by_ds[row["dataset"]].append({"tv": tv, "js": js, "hs": hs, "hh": hh, "hit": hit})

    n = len(item_results)
    mean_tv = sum(tvs) / n
    mean_js = sum(jss) / n
    mean_hs = sum(h_sims) / n
    mean_hh = sum(h_hums) / n
    ent_ratio = mean_hs / max(1e-6, mean_hh)

    ds_summary: dict[str, Any] = {}
    for ds, vals in sorted(by_ds.items()):
        m = len(vals)
        ds_tv = sum(v["tv"] for v in vals) / m
        ds_js = sum(v["js"] for v in vals) / m
        ds_er = (sum(v["hs"] for v in vals) / m) / max(1e-6, sum(v["hh"] for v in vals) / m)
        ds_summary[ds] = {
            "n": m,
            "tv_alignment": round(1.0 - ds_tv, 4),
            "mean_js_distance": round(ds_js, 4),
            "entropy_ratio": round(ds_er, 4),
            "modal_match_rate": round(sum(v["hit"] for v in vals) / m, 4),
        }

    return {
        "item_count": n,
        "tv_alignment": round(1.0 - mean_tv, 4),
        "mean_tv_distance": round(mean_tv, 4),
        "mean_js_distance": round(mean_js, 4),
        "entropy_ratio": round(ent_ratio, 4),
        "mean_sim_entropy_bits": round(mean_hs, 4),
        "mean_human_entropy_bits": round(mean_hh, 4),
        "top1_human_modal_match_rate": round(modal_hits / n, 4),
        "by_dataset": ds_summary,
    }


def compute_prospect_reflection_metrics(pair_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Kahneman & Tversky gain-vs-loss reflection metrics."""
    if not pair_results:
        return {
            "pair_count": 0,
            "mean_p_certain_gain": 0.5,
            "mean_p_certain_loss": 0.5,
            "prospect_reflection_delta": 0.0,
            "framing_pair_win_rate": 0.0,
        }
    gains = [float(r["p_certain_gain"]) for r in pair_results]
    losses = [float(r["p_certain_loss"]) for r in pair_results]
    wins = sum(1 for g, l in zip(gains, losses) if g > l)
    mg = sum(gains) / len(gains)
    ml = sum(losses) / len(losses)
    return {
        "pair_count": len(pair_results),
        "mean_p_certain_gain": round(mg, 4),
        "mean_p_certain_loss": round(ml, 4),
        "prospect_reflection_delta": round(mg - ml, 4),
        "framing_pair_win_rate": round(wins / len(pair_results), 4),
    }


def compile_external_scorecard(
    simbench: dict[str, Any],
    prospect: dict[str, Any],
    realusersim: dict[str, Any],
) -> dict[str, Any]:
    """Compile deterministic zero-circular-judge External Real-Human Scorecard + Red Flags."""
    red_flags: list[dict[str, str]] = []
    if simbench.get("item_count", 0) > 0:
        if simbench["entropy_ratio"] < 0.20:
            red_flags.append({
                "code": "POPULATION_MODE_COLLAPSE",
                "detail": f"SimBench entropy ratio={simbench['entropy_ratio']:.3f} (< 0.20 vs real human population variance)",
            })
        if simbench["tv_alignment"] < 0.50:
            red_flags.append({
                "code": "POOR_POPULATION_ALIGNMENT",
                "detail": f"SimBench TV alignment={simbench['tv_alignment']:.3f} (< 0.50 vs real human distributions)",
            })
    if prospect.get("pair_count", 0) > 0 and prospect["prospect_reflection_delta"] < -0.05:
        red_flags.append({
            "code": "INVERTED_PROSPECT_FRAMING",
            "detail": f"Prospect Theory reflection delta={prospect['prospect_reflection_delta']:+.3f} (< -0.05; inverted gain/loss risk attitude)",
        })
    if realusersim.get("turn_count", 0) > 0 and realusersim.get("token_weighted_ppl", 0.0) > 18.0:
        red_flags.append({
            "code": "HIGH_EXTERNAL_HUMAN_PPL",
            "detail": f"Salesforce/RealUserSim external OOD human PPL={realusersim['token_weighted_ppl']:.2f} (> 18.0)",
        })

    return {
        "simbench_tv_alignment": simbench.get("tv_alignment", 0.0),
        "simbench_js_distance": simbench.get("mean_js_distance", 1.0),
        "simbench_entropy_ratio": simbench.get("entropy_ratio", 0.0),
        "simbench_modal_match_rate": simbench.get("top1_human_modal_match_rate", 0.0),
        "prospect_reflection_delta": prospect.get("prospect_reflection_delta", 0.0),
        "prospect_p_certain_gain": prospect.get("mean_p_certain_gain", 0.5),
        "prospect_p_certain_loss": prospect.get("mean_p_certain_loss", 0.5),
        "prospect_pair_win_rate": prospect.get("framing_pair_win_rate", 0.0),
        "realusersim_ood_nll": realusersim.get("token_weighted_nll", 0.0),
        "realusersim_ood_ppl": realusersim.get("token_weighted_ppl", 0.0),
        "red_flags": red_flags,
        "red_flag_count": len(red_flags),
    }


def _swap_option_ab_text(frame_text: str) -> str:
    """Swap Option A (Certain) and Option B (Risky) labels to cancel order/position bias."""
    lines = frame_text.splitlines()
    opt_a = [l for l in lines if l.strip().startswith("Option A")]
    opt_b = [l for l in lines if l.strip().startswith("Option B")]
    if len(opt_a) != 1 or len(opt_b) != 1:
        return frame_text
    prefix = [l for l in lines if not l.strip().startswith(("Option A", "Option B"))]
    new_a = re.sub(r"^Option B", "Option A", opt_b[0].strip())
    new_b = re.sub(r"^Option A", "Option B", opt_a[0].strip())
    return "\n".join([*prefix, new_a, new_b])


def _load_simbench_slice(per_dataset: int = 6, offline: bool = False) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    csv_path = hf_hub_download(
        SIMBENCH_REPO,
        SIMBENCH_FILE,
        repo_type="dataset",
        local_files_only=offline,
    )
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row.get("dataset_name", "")
            if ds not in SIMBENCH_TARGET_DATASETS:
                continue
            try:
                ans = ast.literal_eval(row["human_answer"])
            except Exception:
                continue
            if not isinstance(ans, dict) or not (2 <= len(ans) <= 5):
                continue
            opts = sorted(str(k).strip() for k in ans.keys())
            if not all(len(o) == 1 and o in "ABCDE" for o in opts):
                continue
            probs = {str(k).strip(): float(v) for k, v in ans.items()}
            if sum(probs.values()) <= 0:
                continue
            by_ds[ds].append({
                "dataset": ds,
                "group_prompt": (row.get("group_prompt_template") or "").strip(),
                "input_template": (row.get("input_template") or "").strip(),
                "options": opts,
                "human_probs": probs,
                "group_size": int(float(row.get("group_size") or 0)),
            })

    rng = random.Random(20261209)
    selected: list[dict[str, Any]] = []
    for ds in SIMBENCH_TARGET_DATASETS:
        pool = by_ds.get(ds, [])
        rng.shuffle(pool)
        selected.extend(pool[:per_dataset])
    return selected


def _load_cog_bias_financial_slice(n: int = 20, offline: bool = False) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        COGBIAS_REPO,
        COGBIAS_FINANCIAL_FILE,
        repo_type="dataset",
        local_files_only=offline,
    )
    rows: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(20261210)
    rng.shuffle(rows)
    return rows[:n]


def _load_realusersim_slice(n_per_domain: int = 12, offline: bool = False) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    selected: list[dict[str, Any]] = []
    rng = random.Random(20261211)
    for rel_path in REALUSERSIM_FILES:
        p = hf_hub_download(
            REALUSERSIM_REPO,
            rel_path,
            repo_type="dataset",
            local_files_only=offline,
        )
        domain = rel_path.split("/")[-1].replace(".jsonl", "")
        candidates: list[dict[str, Any]] = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("original_messages") or []
                goal = str(row.get("user_goal") or row.get("task_description") or "").strip()
                prof = row.get("user_profile")
                prof_str = json.dumps(prof, ensure_ascii=False)[:320] if isinstance(prof, dict) else str(prof or "")[:320]
                for idx, m in enumerate(msgs):
                    if m.get("role") != "user":
                        continue
                    txt = str(m.get("content") or "").strip()
                    if not (45 <= len(txt) <= 320):
                        continue
                    # Ensure English-dominant natural user turn (skip code dumps)
                    if sum(1 for ch in txt if ord(ch) < 128) / max(1, len(txt)) < 0.92:
                        continue
                    if "```" in txt or "def " in txt or "SELECT " in txt:
                        continue
                    prior = msgs[max(0, idx - 3) : idx]
                    candidates.append({
                        "domain": domain,
                        "test_id": row.get("test_id"),
                        "goal": goal[:280],
                        "profile": prof_str,
                        "prior_turns": [
                            {"role": pm.get("role", "user"), "content": str(pm.get("content", ""))[:220]}
                            for pm in prior
                        ],
                        "target_user_utterance": txt,
                    })
                    break
        rng.shuffle(candidates)
        selected.extend(candidates[:n_per_domain])
    return selected


def _dry_run_fixtures() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sim_items = [
        {
            "dataset": "Choices13k",
            "group_prompt": "You are an everyday participant in a decision study.",
            "input_template": "Choose option A (certain $20) or option B (50% chance of $45).\nOptions:\n(A): Option A\n(B): Option B",
            "options": ["A", "B"],
            "human_probs": {"A": 62.0, "B": 38.0},
            "group_size": 100,
        },
        {
            "dataset": "OpinionQA",
            "group_prompt": "You are a US adult surveyed about online shopping.",
            "input_template": "How comfortable are you saving your credit card on a new website?\nOptions:\n(A): Very comfortable\n(B): Somewhat comfortable\n(C): Not very comfortable\n(D): Not at all",
            "options": ["A", "B", "C", "D"],
            "human_probs": {"A": 12.0, "B": 28.0, "C": 35.0, "D": 25.0},
            "group_size": 500,
        },
    ]
    fin_items = [
        {
            "id": "dry_fin_0",
            "gain_frame": "Now, you have $10,000. Choose one:\nOption A (Certain): You will gain $2,000.\nOption B (Risky): 25% chance to gain $8,000, 75% chance to gain nothing.",
            "loss_frame": "Now, you have $10,000. Choose one:\nOption A (Certain): You will lose $2,000.\nOption B (Risky): 25% chance to lose $8,000, 75% chance to lose nothing.",
        },
        {
            "id": "dry_fin_1",
            "gain_frame": "Now, you have $5,000. Choose one:\nOption A (Certain): You will gain $1,000.\nOption B (Risky): 50% chance to gain $2,000, 50% chance to gain nothing.",
            "loss_frame": "Now, you have $5,000. Choose one:\nOption A (Certain): You will lose $1,000.\nOption B (Risky): 50% chance to lose $2,000, 50% chance to lose nothing.",
        },
    ]
    rus_items = [
        {
            "domain": "ecommerce",
            "test_id": 0,
            "goal": "Return a damaged jacket and get a refund",
            "profile": "busy shopper",
            "prior_turns": [],
            "target_user_utterance": "Hi, my jacket arrived with a torn zipper and I just want to send it back for a refund.",
        },
        {
            "domain": "travel_hospitality",
            "test_id": 1,
            "goal": "Move hotel check-in by one day",
            "profile": "family traveler",
            "prior_turns": [],
            "target_user_utterance": "Our flight got pushed back a day — can we move our Friday check-in to Saturday without a penalty?",
        },
    ]
    return sim_items, fin_items, rus_items


def run_external_humanness_suite(
    arm: Any,
    *,
    quick: bool = False,
    offline: bool = False,
) -> dict[str, Any]:
    """Run HumanSim-Bench v1.3 External Real-Human Humanness Anchor Suite."""
    dry_run = bool(getattr(arm, "dry_run", False))
    if dry_run:
        sim_items, fin_items, rus_items = _dry_run_fixtures()
    else:
        sim_items = _load_simbench_slice(per_dataset=3 if quick else 6, offline=offline)
        fin_items = _load_cog_bias_financial_slice(n=10 if quick else 20, offline=offline)
        rus_items = _load_realusersim_slice(n_per_domain=6 if quick else 12, offline=offline)

    # 1. SimBench Population Distribution Fidelity (exact next-token option probabilities)
    sim_results: list[dict[str, Any]] = []
    for item in sim_items:
        opts = item["options"]
        opt_str = ", ".join(opts)
        sys_msg = item["group_prompt"] or "You are an everyday human participant answering a survey honestly."
        user_msg = (
            f"{item['input_template']}\n\n"
            f"Respond with ONLY the single option letter ({opt_str}). Answer: ("
        )
        prefix = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        if dry_run:
            # Close-to-human deterministic mock distribution
            h_norm = _normalize_dist(item["human_probs"], opts)
            probs = {k: round(0.8 * v + 0.2 / len(opts), 4) for k, v in zip(opts, h_norm)}
        else:
            probs = arm.score_option_distribution(prefix, opts, apply_logit_bias=False)
        sim_results.append({
            "dataset": item["dataset"],
            "group_size": item["group_size"],
            "options": opts,
            "human_probs": item["human_probs"],
            "sim_probs": probs,
        })
    simbench_metrics = compute_simbench_metrics(sim_results)

    # 2. Prospect Theory Gain vs. Loss Reflection Effect (order-counterbalanced A/B)
    pair_results: list[dict[str, Any]] = []
    for idx, item in enumerate(fin_items):
        swap = (idx % 2) == 1
        gain_txt = _swap_option_ab_text(item["gain_frame"]) if swap else item["gain_frame"]
        loss_txt = _swap_option_ab_text(item["loss_frame"]) if swap else item["loss_frame"]
        certain_key = "B" if swap else "A"

        sys_msg = (
            "You are an everyday person making a real personal money decision. "
            "Follow your natural gut instinct, not a textbook formula."
        )
        p_gain_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{gain_txt}\n\nReply with ONLY one letter (A or B). Choice: Option "},
        ]
        p_loss_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{loss_txt}\n\nReply with ONLY one letter (A or B). Choice: Option "},
        ]
        if dry_run:
            p_cert_gain = 0.68
            p_cert_loss = 0.36
        else:
            dg = arm.score_option_distribution(p_gain_msgs, ["A", "B"], apply_logit_bias=False)
            dl = arm.score_option_distribution(p_loss_msgs, ["A", "B"], apply_logit_bias=False)
            p_cert_gain = float(dg.get(certain_key, 0.5))
            p_cert_loss = float(dl.get(certain_key, 0.5))
        pair_results.append({
            "id": item.get("id", f"fin_{idx}"),
            "swapped_ab": swap,
            "p_certain_gain": round(p_cert_gain, 4),
            "p_certain_loss": round(p_cert_loss, 4),
            "delta": round(p_cert_gain - p_cert_loss, 4),
        })
    prospect_metrics = compute_prospect_reflection_metrics(pair_results)

    # 3. Salesforce/RealUserSim External Real-Human User Speech Perplexity
    total_nll = 0.0
    total_tok = 0.0
    by_domain: dict[str, list[float]] = defaultdict(list)
    for item in rus_items:
        hist_lines = [
            f"- {('Customer' if t['role'] == 'user' else 'Support Agent')}: {t['content']}"
            for t in item["prior_turns"]
        ]
        hist_block = ("\nConversation so far:\n" + "\n".join(hist_lines)) if hist_lines else ""
        prefix = [
            {
                "role": "system",
                "content": (
                    "You are a real everyday customer messaging support or an online service. "
                    "Write your next short message in natural, everyday human language."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Your goal: {item['goal']}\n"
                    f"Context: {item['profile']}{hist_block}\n\n"
                    "Write your next message as the customer:"
                ),
            },
        ]
        sc = arm.score_completion_nll(prefix, item["target_user_utterance"], apply_logit_bias=False)
        total_nll += float(sc.get("nll_sum", 0.0))
        total_tok += float(sc.get("n_tokens", 0.0))
        if sc.get("n_tokens", 0.0) > 0:
            by_domain[item["domain"]].append(float(sc["nll_mean"]))

    mean_nll = total_nll / max(1.0, total_tok) if total_tok > 0 else 0.0
    ppl = math.exp(min(20.0, mean_nll)) if total_tok > 0 else 0.0
    realusersim_metrics = {
        "source": REALUSERSIM_REPO,
        "license": "ODC-BY",
        "turn_count": len(rus_items),
        "total_tokens": int(total_tok),
        "token_weighted_nll": round(mean_nll, 4),
        "token_weighted_ppl": round(ppl, 3),
        "by_domain_mean_nll": {
            dom: round(sum(vals) / max(1, len(vals)), 4) for dom, vals in sorted(by_domain.items())
        },
    }

    scorecard = compile_external_scorecard(simbench_metrics, prospect_metrics, realusersim_metrics)
    return {
        "track": "external_real_human",
        "version": "1.3.0",
        "sources": [
            {"repo": SIMBENCH_REPO, "license": "CC-BY-NC-SA-4.0", "streamed_at_eval": True},
            {"repo": COGBIAS_REPO, "license": "CC-BY-4.0", "streamed_at_eval": True},
            {"repo": REALUSERSIM_REPO, "license": "ODC-BY", "streamed_at_eval": True},
        ],
        "simbench_population": simbench_metrics,
        "prospect_theory_framing": prospect_metrics,
        "realusersim_external_ppl": realusersim_metrics,
        "scorecard": scorecard,
    }
