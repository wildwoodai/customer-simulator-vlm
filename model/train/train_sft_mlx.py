"""
Stage 1 · Local Apple Silicon 4-bit QLoRA SFT Trainer (mlx-vlm 0.8+ native engine).

Fine-tunes the language backbone of Qwen2.5-VL-7B-Instruct-4bit (vision encoder frozen
by default in mlx_vlm.train unless --train-vision is passed) on our composite
Psych-101 + WildChat-1M + HumanLM UX corpus with gradient checkpointing and a 26 GB
UMA memory cap safe for 32 GB Apple Silicon Macs.

Usage:
  uv run python train/train_sft_mlx.py --iters 400 --lr 1e-5
  uv run python train/train_sft_mlx.py --dry-run
"""

from __future__ import annotations

import argparse
import json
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
    parser = argparse.ArgumentParser(description="Local MLX 4-bit QLoRA SFT for CustomerVLM-7B")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data", default=str(ARTIFACTS_DIR / "datasets" / "sft"))
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "adapters" / "sft"))
    parser.add_argument("--resume-adapter", default=None, help="Optional adapter directory/file to resume SFT from")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-memory-gb", type=float, default=26.0)
    parser.add_argument("--clear-cache-threshold", type=int, default=1)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--steps-per-eval", type=int, default=60)
    parser.add_argument("--lr-schedule", default=None, help="Optional mlx_vlm schedule, e.g. cosine_decay")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-init", type=float, default=1e-6)
    parser.add_argument("--train-type", choices=["lora", "dora"], default="lora")
    parser.add_argument("--dry-run", action="store_true", help="Validate exact mlx_vlm.train config without downloading weights")
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not (data_dir / "train.jsonl").exists():
        raise SystemExit(
            f"Missing {data_dir / 'train.jsonl'}. Run `uv run python data/build_corpus.py` first."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "train_progress.jsonl"

    cmd = [
        *resolve_mlx_vlm_train(),
        "--task", "vlm",
        "--algorithm", "sft",
        "--train-type", args.train_type,
        "--model", args.model,
        "--data", str(data_dir),
        "--output-path", str(out_dir),
        "--iters", str(args.iters),
        "--batch-size", str(args.batch_size),
        "--gradient-accumulation-steps", str(args.grad_accum),
        "--learning-rate", str(args.lr),
        "--lora-rank", str(args.lora_rank),
        "--lora-alpha", str(args.lora_alpha),
        "--max-seq-length", str(args.max_seq_length),
        "--max-memory-gb", str(args.max_memory_gb),
        "--clear-cache-threshold", str(args.clear_cache_threshold),
        "--val-batches", str(args.val_batches),
        "--grad-checkpoint",
        "--train-on-completions",
        "--steps-per-report", "10",
        "--steps-per-eval", str(args.steps_per_eval),
        "--steps-per-save", "100",
        "--progress-file", str(progress_file),
    ]
    if args.lr_schedule:
        cmd.extend(["--lr-schedule", str(args.lr_schedule), "--warmup-init", str(args.warmup_init)])
        if args.warmup_steps > 0:
            cmd.extend(["--warmup-steps", str(args.warmup_steps)])
    if args.resume_adapter:
        cmd.extend(["--resume-adapter-file", str(args.resume_adapter)])
    if args.dry_run:
        cmd.append("--dry-run")

    (out_dir / "sft_config.json").write_text(
        json.dumps({"stage": "sft_qlora_mlx", "command": cmd}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[CustomerVLM SFT] Command: {' '.join(cmd)}", flush=True)
    # Run mlx_vlm.train in-process AFTER applying Qwen2.5-VL variable-length RoPE patch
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
        print(f"[CustomerVLM SFT] Finished! Adapters saved to {out_dir}")


if __name__ == "__main__":
    main()
