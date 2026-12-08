"""
Composite Dataset Pipeline for CustomerVLM-7B (SFT + Adversarial Naturalness DPO).

Combines four permissive, research-backed sources into MLX-ready JSONL splits:
  1. marcelbinz/Psych-101 (Apache 2.0) — empirical human choices, risk & loss aversion
  2. allenai/WildChat-1M (ODC-By) — real, short, non-assistant human utterances
  3. seed_ux_traces.jsonl (+ optional custom real-user UX logs) — HumanLM latent-state
     UX failure traces (wrong turns, self-blame, mental-model traps, workarounds, churn)
  4. Adversarial Naturalness DPO pairs (UserLM-2.0 + ELEPHANT) — chosen raw human speech
     vs. rejected diplomatic RLHF assistant / UX-consultant critiques

Usage:
  uv run python data/build_corpus.py --seed-only                  # Fast offline smoke build
  uv run python data/build_corpus.py --psych 4000 --wildchat 3000 # Full streaming HF build
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from customerlm.server import ACTOR_SYSTEM_PROMPT

DATA_DIR = Path(__file__).resolve().parent
ARTIFACTS_DATA_DIR = DATA_DIR.parent / "artifacts" / "datasets"
SEED_FILE = DATA_DIR / "seed_ux_traces.jsonl"


def _load_seed_examples(seed_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    with seed_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            user_prompt = (
                f"Persona: {row['persona']}\n"
                f"Goal: {row['goal']}\n"
                f"What you see above the fold: {row['screen_context']}\n"
                f"React naturally right now."
            )
            sft_rows.append(
                {
                    "source": "seed_ux_traces",
                    "category": row.get("category", "ux"),
                    "messages": [
                        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": row["chosen"]},
                    ],
                }
            )
            if row.get("rejected"):
                dpo_rows.append(
                    {
                        "source": "seed_ux_dpo",
                        "category": row.get("category", "ux"),
                        "chosen": [
                            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": row["chosen"]},
                        ],
                        "rejected": [
                            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": row["rejected"]},
                        ],
                    }
                )
    return sft_rows, dpo_rows


def _stream_psych101(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Stream trial-by-trial human psychology choices from marcelbinz/Psych-101 (Apache 2.0)."""
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("marcelbinz/Psych-101", split="train", streaming=True)
    rows: list[dict[str, Any]] = []
    for sample in ds:
        text = str(sample.get("text", "")).strip()
        if len(text) < 120 or len(text) > 1800:
            continue
        # Extract the final human decision token bracketed as <<choice>> in Psych-101 transcripts
        matches = list(re.finditer(r"<<([^<>]{1,40})>>", text))
        if not matches:
            continue
        last = matches[-1]
        context = text[: last.start()].strip()[-1100:]
        human_choice = last.group(1).strip()
        exp_name = str(sample.get("experiment", "human-decision-task"))

        rows.append(
            {
                "source": "psych-101",
                "category": exp_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are simulating a real human participant making an intuitive decision "
                            "under bounded rationality, uncertainty, and real human risk biases."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nRespond with your next real human choice inside << >>.",
                    },
                    {"role": "assistant", "content": f"<<{human_choice}>>"},
                ],
            }
        )
        if len(rows) >= limit:
            break
    rng.shuffle(rows)
    return rows


def _stream_wildchat_user_turns(limit: int, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Stream allenai/WildChat-1M (ODC-By) and extract short, authentic human user utterances
    (UserLM turn-flipping pattern) + construct anti-assistant DPO pairs.
    """
    if limit <= 0:
        return [], []
    from datasets import load_dataset

    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for sample in ds:
        if sample.get("language") != "English":
            continue
        conv = sample.get("conversation") or []
        if len(conv) < 4:
            continue
        # Look for natural follow-up human turns (turn 2 or 4) that are brief, messy, non-code
        for idx in (2, 4):
            if idx >= len(conv):
                continue
            prev_assistant = str(conv[idx - 1].get("content", "")).strip()
            user_turn = str(conv[idx].get("content", "")).strip()
            if not (12 <= len(user_turn) <= 180):
                continue
            if "```" in user_turn or "http://" in user_turn or "https://" in user_turn:
                continue
            if len(prev_assistant) < 40:
                continue

            prompt = (
                "You are a normal everyday human reacting naturally to what a software tool just showed you.\n"
                f"What the screen/tool just showed:\n{prev_assistant[:500]}\n\n"
                "Reply in 1-2 short, candid spoken sentences as a real person (never polite AI assistant prose)."
            )
            sft_rows.append(
                {
                    "source": "wildchat-flipped",
                    "category": "natural_human_voice",
                    "messages": [
                        {"role": "system", "content": "Speak strictly like an impatient, candid real human user."},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": user_turn},
                    ],
                }
            )
            if len(dpo_rows) < limit // 3:
                dpo_rows.append(
                    {
                        "source": "wildchat_vs_assistant_dpo",
                        "category": "anti_assistant_bias",
                        "chosen": [
                            {"role": "system", "content": "Speak strictly like an impatient, candid real human user."},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": user_turn},
                        ],
                        "rejected": [
                            {"role": "system", "content": "Speak strictly like an impatient, candid real human user."},
                            {"role": "user", "content": prompt},
                            {
                                "role": "assistant",
                                "content": (
                                    "While the response is generally intuitive and well-organized, "
                                    "it would be helpful to have a clearer indication of the next step to enhance the experience."
                                ),
                            },
                        ],
                    }
                )
            break
        if len(sft_rows) >= limit:
            break

    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    return sft_rows, dpo_rows


def _write_split(out_dir: Path, rows: list[dict[str, Any]], val_ratio: float = 0.1) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(rows) <= 2:
        train_rows, valid_rows = rows, rows
    else:
        n_val = max(1, int(round(len(rows) * val_ratio)))
        valid_rows = rows[:n_val]
        train_rows = rows[n_val:]

    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for item in subset:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"train": len(train_rows), "valid": len(valid_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CustomerVLM-7B SFT & DPO datasets")
    parser.add_argument("--seed-only", action="store_true", help="Build offline using only curated seed_ux_traces.jsonl")
    parser.add_argument("--psych", type=int, default=4000, help="Max Psych-101 human choice trials to sample")
    parser.add_argument("--wildchat", type=int, default=3000, help="Max WildChat-1M flipped user turns to sample")
    parser.add_argument("--seed-repeat", type=int, default=4, help="Upweight factor for high-signal UX seed traces")
    parser.add_argument("--custom-traces", type=str, default="", help="Optional path to extra JSONL UX traces")
    parser.add_argument("--out", type=str, default=str(ARTIFACTS_DATA_DIR))
    parser.add_argument("--rng-seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    out_root = Path(args.out)

    seed_sft, seed_dpo = _load_seed_examples(SEED_FILE)
    if args.custom_traces:
        extra_sft, extra_dpo = _load_seed_examples(Path(args.custom_traces))
        seed_sft.extend(extra_sft)
        seed_dpo.extend(extra_dpo)

    # Upweight structured XML UX DPO pairs so future DPO runs preserve <next_action>/<mental_model> tags cleanly
    all_sft = seed_sft * max(1, args.seed_repeat)
    all_dpo = seed_dpo * max(12, args.seed_repeat * 3)

    psych_count = 0
    wildchat_count = 0
    if not args.seed_only:
        psych_rows = _stream_psych101(args.psych, rng)
        psych_count = len(psych_rows)
        all_sft.extend(psych_rows)

        wc_sft, wc_dpo = _stream_wildchat_user_turns(args.wildchat, rng)
        wildchat_count = len(wc_sft)
        all_sft.extend(wc_sft)
        all_dpo.extend(wc_dpo)

    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)

    sft_counts = _write_split(out_root / "sft", all_sft)
    dpo_counts = _write_split(out_root / "dpo", all_dpo)

    manifest = {
        "status": "corpus_built",
        "outDir": str(out_root),
        "sources": {
            "seed_ux_unique": len(seed_sft),
            "psych_101": psych_count,
            "wildchat_flipped": wildchat_count,
        },
        "sft": sft_counts,
        "dpo": dpo_counts,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    # Prevent Hugging Face streaming/fsspec background threads from hanging process exit
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
