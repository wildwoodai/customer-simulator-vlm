"""
On-Policy Multimodal VLM GRPO Trainer Wrapper for Apple Silicon MLX (`mlx-vlm 0.8.4`).

Applies our Qwen2.5-VL variable-length RoPE patch before launching `mlx_vlm.train --algorithm grpo`
with Dr.GRPO + DAPO asymmetric clipping and custom verifiable Python reward callbacks.

Usage:
  HF_HUB_OFFLINE=1 uv run python train/train_grpo_mlx.py \
    --data artifacts/datasets_grpo_adult \
    --out artifacts/adapters/customervlm-v4-5-grpo \
    --resume-adapter artifacts/adapters/customervlm-v3-lora/adapters.safetensors \
    --lora-rank 32 --lora-alpha 64 \
    --reward-functions r_format_and_voice,r_persona_fingerprint,r_visual_grounding,r_trajectory_pacing,r_prospect_framing \
    --reward-weights "[1.0,1.4,1.8,1.2,1.0]" \
    --iters 60 --group-size 4 --lr 3e-6
"""

from __future__ import annotations

import argparse
import json
import shutil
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
    parser = argparse.ArgumentParser(description="Local MLX On-Policy Multimodal VLM GRPO Trainer")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume-adapter", required=True)
    parser.add_argument("--reward-functions-file", default=str(Path(__file__).resolve().parent / "grpo_rewards.py"))
    parser.add_argument("--reward-functions", required=True)
    parser.add_argument("--reward-weights", required=True)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=145)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--min-lr", type=float, default=5e-7)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon-high", type=float, default=0.28)
    parser.add_argument("--grpo-loss-type", choices=["grpo", "bnpo", "dr_grpo"], default="dr_grpo")
    parser.add_argument("--max-memory-gb", type=float, default=26.0)
    parser.add_argument("--steps-per-report", type=int, default=5)
    parser.add_argument("--steps-per-save", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "grpo_progress.jsonl"

    # CRITICAL: Upcast float16/bfloat16 soup adapters to float32 before Adam/AdamW GRPO!
    # In float16, optimizer eps=1e-8 underflows to 0.0 and triggers instant NaN on optimizer_step=1.
    resume_path = Path(args.resume_adapter)
    if not args.dry_run and resume_path.exists():
        import mlx.core as mx

        w = mx.load(str(resume_path))
        sample_dtype = next(iter(w.values())).dtype
        if sample_dtype != mx.float32:
            fp32_path = out_dir / "_resume_fp32_adapters.safetensors"
            mx.save_safetensors(str(fp32_path), {k: v.astype(mx.float32) for k, v in w.items()})
            src_cfg = resume_path.parent / "adapter_config.json"
            if src_cfg.exists():
                shutil.copy2(src_cfg, out_dir / "adapter_config.json")
            print(f"[CustomerVLM GRPO] Upcast {sample_dtype} -> float32 resume adapter: {fp32_path}", flush=True)
            resume_path = fp32_path

    cmd = [
        *resolve_mlx_vlm_train(),
        "--task", "vlm",
        "--algorithm", "grpo",
        "--train-type", "lora",
        "--model", args.model,
        "--data", str(args.data),
        "--output-path", str(out_dir),
        "--resume-adapter-file", str(resume_path),
        "--reward-functions-file", str(args.reward_functions_file),
        "--reward-functions", args.reward_functions,
        "--reward-weights", args.reward_weights,
        "--iters", str(args.iters),
        "--batch-size", str(args.batch_size),
        "--gradient-accumulation-steps", str(args.grad_accum),
        "--group-size", str(args.group_size),
        "--max-completion-length", str(args.max_completion_length),
        "--max-seq-length", str(args.max_seq_length),
        "--temperature", str(args.temperature),
        "--top-p", "0.95",
        "--learning-rate", str(args.lr),
        "--min-learning-rate", str(args.min_lr),
        "--lr-schedule", "cosine_decay",
        "--warmup-steps", str(args.warmup_steps),
        "--warmup-init", str(min(args.lr * 0.25, 1e-6)),
        "--lora-rank", str(args.lora_rank),
        "--lora-alpha", str(args.lora_alpha),
        "--lora-dropout", "0.0",
        "--beta", str(args.beta),
        "--epsilon", str(args.epsilon),
        "--epsilon-high", str(args.epsilon_high),
        "--grpo-loss-type", args.grpo_loss_type,
        "--max-memory-gb", str(args.max_memory_gb),
        "--clear-cache-threshold", "1",
        "--grad-checkpoint",
        "--grad-clip", "1.0",
        "--val-batches", "1",
        "--steps-per-report", str(args.steps_per_report),
        "--steps-per-eval", "999999",
        "--steps-per-save", str(args.steps_per_save),
        "--progress-file", str(progress_file),
    ]
    if args.dry_run:
        cmd.append("--dry-run")

    (out_dir / "grpo_config.json").write_text(
        json.dumps({"stage": "grpo_vlm_mlx", "command": cmd}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[CustomerVLM GRPO] Command: {' '.join(cmd)}", flush=True)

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
        print(f"[CustomerVLM GRPO] Finished! Adapters saved to {out_dir}")


if __name__ == "__main__":
    main()
