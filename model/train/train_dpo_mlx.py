"""
Stage 2 · Local Apple Silicon Adversarial Naturalness DPO Trainer (mlx-vlm 0.8+ native DPO).

Runs Direct Preference Optimization (UserLM-2.0 + ELEPHANT recipe) starting from Stage 1 SFT
LoRA adapters, penalizing RLHF diplomatic hedges, UX jargon, and sycophancy while rewarding
fragmented human think-aloud and bounded-rationality decisions.

Can optionally fuse & quantize directly into `model/artifacts/customervlm-7b-mlx` via `--export`.

Usage:
  uv run python train/train_dpo_mlx.py --iters 160 --beta 0.1
  uv run python train/train_dpo_mlx.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from customerlm.config import ARTIFACTS_DIR, DEFAULT_MODEL_ID


def resolve_mlx_vlm_train() -> list[str]:
    bin_path = Path(sys.executable).parent / "mlx_vlm.train"
    if bin_path.exists():
        return [str(bin_path)]
    found = shutil.which("mlx_vlm.train")
    if found:
        return [found]
    return [sys.executable, "-m", "mlx_vlm.train"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MLX Adversarial Naturalness DPO trainer")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--sft-adapter", default=str(ARTIFACTS_DIR / "adapters" / "sft"))
    parser.add_argument("--data", default=str(ARTIFACTS_DIR / "datasets" / "dpo"))
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "adapters" / "dpo"))
    parser.add_argument("--iters", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--spl-alpha", type=float, default=1.0, help="SPL-DPO decoupled entropy weight alpha (used when --loss-type spl or spl_dpop)")
    parser.add_argument("--loss-type", default="sigmoid", help="sigmoid, hinge, ipo, dpop, spl, or spl_dpop")
    parser.add_argument("--delta", type=float, default=0.35, help="Positive log-prob floor penalty scale for spl_dpop/dpop")
    parser.add_argument("--nll-weight", type=float, default=0.0, help="Optional RPO NLL regularizer weight on chosen log-prob (keeps OOD PPL low)")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-memory-gb", type=float, default=27.0)
    parser.add_argument("--clear-cache-threshold", type=int, default=1)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--steps-per-eval", type=int, default=25)
    parser.add_argument("--export", action="store_true", help="Also export fused quantized standalone MLX model after DPO")
    parser.add_argument("--export-path", default=str(ARTIFACTS_DIR / "customervlm-7b-mlx"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not (data_dir / "train.jsonl").exists():
        raise SystemExit(
            f"Missing {data_dir / 'train.jsonl'}. Run `uv run python data/build_corpus.py` first."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "dpo_progress.jsonl"

    cmd = [
        *resolve_mlx_vlm_train(),
        "--task", "vlm",
        "--algorithm", "dpo",
        "--train-type", "lora",
        "--model", args.model,
        "--data", str(data_dir),
        "--output-path", str(out_dir),
        "--iters", str(args.iters),
        "--batch-size", str(args.batch_size),
        "--gradient-accumulation-steps", str(args.grad_accum),
        "--learning-rate", str(args.lr),
        "--beta", str(args.beta),
        "--loss-type", args.loss_type,
        "--delta", str(args.delta),
        "--lora-rank", str(args.lora_rank),
        "--lora-alpha", str(args.lora_alpha),
        "--max-seq-length", str(args.max_seq_length),
        "--max-memory-gb", str(args.max_memory_gb),
        "--clear-cache-threshold", str(args.clear_cache_threshold),
        "--val-batches", str(args.val_batches),
        "--grad-checkpoint",
        "--steps-per-report", "10",
        "--steps-per-eval", str(args.steps_per_eval),
        "--steps-per-save", "40",
        "--progress-file", str(progress_file),
    ]

    sft_dir = Path(args.sft_adapter)
    if sft_dir.exists() and any(sft_dir.glob("*.safetensors")):
        cmd.extend(["--resume-adapter-file", str(sft_dir)])

    if args.export:
        cmd.extend(["--export-model-path", args.export_path, "--export-quantize"])

    if args.dry_run:
        cmd.append("--dry-run")

    (out_dir / "dpo_config.json").write_text(
        json.dumps({"stage": "dpo_naturalness_mlx", "command": cmd}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[CustomerVLM DPO] Command: {' '.join(cmd)}", flush=True)
    os.environ["CUSTOMERLM_SPL_ALPHA"] = str(args.spl_alpha)
    os.environ["CUSTOMERLM_SPL_NLL_WEIGHT"] = str(args.nll_weight)
    from customerlm.mlx_patches import apply_mlx_vlm_patches
    from mlx_vlm import train as mlx_vlm_train

    apply_mlx_vlm_patches()
    old_argv = sys.argv
    try:
        sys.argv = ["mlx_vlm.train", *cmd[1:]]
        mlx_vlm_train.main()
    finally:
        sys.argv = old_argv
    if not args.dry_run:
        print(f"[CustomerVLM DPO] Finished! Adapters saved to {out_dir}")


if __name__ == "__main__":
    main()
