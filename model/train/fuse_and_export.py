"""
Fuse trained CustomerVLM LoRA/DPO adapters into a standalone local Apple Silicon MLX model
(or convert a cloud-trained Hugging Face bf16 checkpoint to 4-bit MLX via `mlx_vlm.convert`).

Usage:
  uv run python train/fuse_and_export.py
  uv run python train/fuse_and_export.py --from-hf artifacts/customervlm-7b-merged
  uv run python train/fuse_and_export.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from customerlm.config import ARTIFACTS_DIR, DEFAULT_MODEL_ID


def resolve_bin(name: str) -> list[str]:
    p = Path(sys.executable).parent / name
    if p.exists():
        return [str(p)]
    found = shutil.which(name)
    return [found] if found else [sys.executable, "-m", name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export standalone local MLX CustomerVLM-7B")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--from-hf", default="", help="Convert a cloud-merged Hugging Face bf16 directory to 4-bit MLX")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "customervlm-7b-mlx"))
    parser.add_argument("--q-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--upload-repo", default="", help="Optional Hugging Face repo ID to publish MLX weights")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.from_hf:
        cmd = [
            *resolve_bin("mlx_vlm.convert"),
            "--hf-path", args.from_hf,
            "--mlx-path", args.out,
            "-q",
            "--q-bits", str(args.q_bits),
        ]
        if args.upload_repo:
            cmd.extend(["--upload-repo", args.upload_repo])
        if args.dry_run:
            print(json.dumps({"status": "dry_run", "mode": "hf_to_mlx_convert", "command": cmd}, indent=2))
            return
        subprocess.run(cmd, check=True)
        print(f"[CustomerVLM] Converted cloud HF model -> local MLX at {args.out}")
        return

    adapter_path = args.adapter_path
    if not adapter_path:
        for cand in (ARTIFACTS_DIR / "adapters" / "dpo", ARTIFACTS_DIR / "adapters" / "sft"):
            if cand.exists() and any(cand.glob("*.safetensors")):
                adapter_path = str(cand)
                break
    if not adapter_path and not args.dry_run:
        raise SystemExit(
            "No trained adapters found in model/artifacts/adapters/{dpo,sft}. Run train_sft_mlx.py first."
        )

    # Use mlx_vlm.train zero-iter export or mlx_lm.fuse depending on adapter type
    cmd = [
        *resolve_bin("mlx_vlm.train"),
        "--task", "vlm",
        "--algorithm", "sft",
        "--model", args.model,
        "--data", str(ARTIFACTS_DIR / "datasets" / "sft"),
        "--resume-adapter-file", adapter_path or str(ARTIFACTS_DIR / "adapters" / "dpo"),
        "--iters", "0",
        "--export-model-path", args.out,
        "--export-quantize",
    ]
    if args.dry_run:
        cmd.append("--dry-run")

    print(f"[CustomerVLM Export] Command: {' '.join(cmd)}", flush=True)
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
        print(f"[CustomerVLM] Standalone fused MLX model ready at: {args.out}")


if __name__ == "__main__":
    main()
