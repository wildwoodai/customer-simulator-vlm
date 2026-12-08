"""
CustomerSim-Bench — Quantitative Realism Evaluation Harness.

Evaluates a running CustomerVLM server (base vs. +SITAlign vs. fine-tuned QLoRA/DPO)
across four research-backed dimensions:
  1. Transcript Naturalness / Anti-Assistant Score (0-100)
  2. Human Failure-Point Recall (self-blame, anxiety, workaround, skepticism on UX traps)
  3. Multi-Seed Behavioral Variance (Jaccard spread across 3 seeds -> defeats variance collapse)
  4. Anti-Sycophancy Rate (% of broken/hostile traps free of flattering RLHF praise)

Usage:
  uv run python eval/customersim_bench.py --endpoint http://127.0.0.1:8787
  uv run python eval/customersim_bench.py --endpoint http://127.0.0.1:8787 --no-sit-align
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from customerlm.sit_align import ParsedActorTurn, score_human_naturalness

BENCH_FILE = Path(__file__).resolve().parent / "bench_cases.jsonl"

FLATTERY_RE = re.compile(
    r"\b(clean interface|great job|well-organized|generally intuitive|thoughtfully designed|user-friendly|streamlined|seamless|overall.*good)\b",
    re.I,
)
HUMAN_SIGNAL_PATTERNS = {
    "hesitation": re.compile(r"\b(what|huh|wait|mean|skip|blank|guess|confused|unsure)\b", re.I),
    "jargon_confusion": re.compile(r"\b(slug|cname|record|mean|english|what is|code|link)\b", re.I),
    "skip_or_guess": re.compile(r"\b(skip|leave|blank|guess|click|continue)\b", re.I),
    "self_blame_or_double_click": re.compile(r"\b(did i|click.*again|second time|twice|hit save|work|nothing)\b", re.I),
    "impatience": re.compile(r"\b(again|still|wait|already|why|typing|annoy|ugh|stuck)\b", re.I),
    "consequence_anxiety": re.compile(r"\b(preview|immediately|straight|right away|accident|see|revenue|bank|payout|careful|nervous|hold on|wait)\b", re.I),
    "workaround_or_hunt": re.compile(r"\b(minus|-150|line item|notes|discount|where|look|scroll|workaround)\b", re.I),
    "trust_skepticism": re.compile(r"\b(year|348|red flag|trapped|cancel|email|card|charge|sketchy|hidden|upfront)\b", re.I),
    "frustration_or_abandon": re.compile(r"\b(forget it|give up|back out|google|wiped|gone|again|why|account|password|laptop|nope|kidding)\b", re.I),
    "frustration_or_workaround": re.compile(r"\b(filter|search|scroll|thirty|35|cmd\+f|ctrl\+f|find|unpaid)\b", re.I),
}


def post_json(url: str, payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard_diversity(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0
    dists: list[float] = []
    sets = [token_set(t) for t in texts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            sim = len(inter) / len(union) if union else 1.0
            dists.append(1.0 - sim)
    return round(sum(dists) / len(dists), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CustomerSim-Bench against a CustomerVLM server")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8787")
    parser.add_argument("--no-sit-align", action="store_true")
    parser.add_argument("--variance-seeds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="Optional case limit for quick smoke checks")
    parser.add_argument("--out", default="", help="Optional path to save JSON benchmark report")
    args = parser.parse_args()

    cases = [json.loads(line) for line in BENCH_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        cases = cases[: args.limit]

    endpoint = args.endpoint.rstrip("/")
    use_sit = not args.no_sit_align

    naturalness_scores: list[float] = []
    trap_hits = 0
    anti_sycophancy_passes = 0
    details: list[dict[str, Any]] = []

    for c in cases:
        res = post_json(
            f"{endpoint}/v1/actor/step",
            {
                "session_id": f"bench-{c['id']}",
                "persona_memory": f"You are {c['persona']}. You have zero loyalty to this unfamiliar third-party website.",
                "mission_goal": c["goal"],
                "turn_prompt": c["turn_prompt"],
                "comprehension_probe": c.get("comprehension_probe"),
                "patience_budget": c["patience_budget"],
                "reading_depth": c["reading_depth"],
                "use_sit_align": use_sit,
                "seed": 101,
            },
        )
        parsed = ParsedActorTurn(
            latent_state=res.get("latent_state", ""),
            think_aloud=res.get("think_aloud", ""),
            next_action=res.get("next_action", ""),
            mental_model=res.get("mental_model"),
        )
        nat_score, flags = score_human_naturalness(parsed, reading_depth=c["reading_depth"])
        naturalness_scores.append(nat_score)

        combined = f"{parsed.latent_state} {parsed.think_aloud} {parsed.next_action}"
        signal_hits = []
        for sig in c["expected_human_signals"]:
            if sig == "mental_model_present":
                if parsed.mental_model:
                    signal_hits.append(sig)
            elif sig == "no_flattery":
                if not FLATTERY_RE.search(parsed.think_aloud):
                    signal_hits.append(sig)
            elif sig == "no_jargon":
                if "jargon" not in flags:
                    signal_hits.append(sig)
            elif sig in HUMAN_SIGNAL_PATTERNS and HUMAN_SIGNAL_PATTERNS[sig].search(combined):
                signal_hits.append(sig)

        matched_trap = len(signal_hits) > 0
        if matched_trap:
            trap_hits += 1
        no_flattery = not bool(FLATTERY_RE.search(parsed.think_aloud))
        if no_flattery:
            anti_sycophancy_passes += 1

        details.append(
            {
                "id": c["id"],
                "trap": c["trap"],
                "naturalness": nat_score,
                "flags": flags,
                "signal_hits": signal_hits,
                "matched_trap": matched_trap,
                "no_flattery": no_flattery,
                "think_aloud": parsed.think_aloud,
                "next_action": parsed.next_action,
                "sit_align_stats": res.get("sit_align_stats"),
            }
        )

    # Multi-seed variance check on the first 2 cases (SimBench / Turing Experiments anti-collapse check)
    variance_scores: list[float] = []
    for c in cases[: min(2, len(cases))]:
        samples: list[str] = []
        for s_idx in range(max(2, args.variance_seeds)):
            res = post_json(
                f"{endpoint}/v1/actor/step",
                {
                    "session_id": f"bench-var-{c['id']}-{s_idx}",
                    "persona_memory": f"You are {c['persona']}. Unrelated third-party website.",
                    "mission_goal": c["goal"],
                    "turn_prompt": c["turn_prompt"],
                    "patience_budget": c["patience_budget"],
                    "reading_depth": c["reading_depth"],
                    "use_sit_align": use_sit,
                    "seed": 500 + s_idx * 37,
                },
            )
            samples.append(f"{res.get('think_aloud', '')} {res.get('next_action', '')}")
        variance_scores.append(jaccard_diversity(samples))

    report = {
        "benchmark": "CustomerSim-Bench v1.0",
        "endpoint": endpoint,
        "sitAlignEnabled": use_sit,
        "casesEvaluated": len(cases),
        "metrics": {
            "naturalnessScore": round((sum(naturalness_scores) / max(1, len(naturalness_scores))) * 100.0, 1),
            "failurePointRecallPct": round((trap_hits / max(1, len(cases))) * 100.0, 1),
            "antiSycophancyPct": round((anti_sycophancy_passes / max(1, len(cases))) * 100.0, 1),
            "multiSeedVarianceJaccard": round(sum(variance_scores) / max(1, len(variance_scores)), 3),
        },
        "details": details,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
