"""
Optional Cloud GPU Trainer (Full bf16 LoRA SFT + DPO on GCP A100 / L4).

Use this ONLY if you upgrade a Google Cloud Free Trial billing account (unlocking
GPU quota while staying inside your $300 welcome credit — ~$20-$40 per run) and
want full-precision bf16 training over 50k+ Psych-101/WildChat/UX examples.

After training completes, download the merged Hugging Face directory to your Mac
and convert once to 4-bit/8-bit Apple MLX for $0 forever local inference:
  python -m mlx_vlm.convert --hf-path ./customervlm-7b-merged -q --mlx-path ./artifacts/customervlm-7b-mlx

Install cloud deps on the GPU VM:
  uv sync --extra train-cloud
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Full bf16 LoRA SFT + DPO on GCP A100/L4")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--sft-data", default="artifacts/datasets/sft/train.jsonl")
    parser.add_argument("--dpo-data", default="artifacts/datasets/dpo/train.jsonl")
    parser.add_argument("--out-dir", default="artifacts/customervlm-7b-merged")
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = {
        "stage": "cloud_bf16_sft_plus_dpo",
        "base_model": args.base_model,
        "sft_data": args.sft_data,
        "dpo_data": args.dpo_data,
        "out_dir": args.out_dir,
        "recommended_gcp_vm": "g2-standard-12 (1x L4 24GB) or a2-highgpu-1g (1x A100 40GB/80GB)",
        "post_export_mac_command": f"python -m mlx_vlm.convert --hf-path {args.out_dir} -q --mlx-path artifacts/customervlm-7b-mlx",
    }
    if args.dry_run:
        print(json.dumps({"status": "dry_run", **plan}, indent=2))
        return

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    processor = AutoProcessor.from_pretrained(args.base_model)
    model = AutoModelForVision2Seq.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Freeze vision encoder; apply high-rank bf16 LoRA to language projections
    for name, p in model.named_parameters():
        if "visual" in name or "vision" in name:
            p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    # Stage 1: SFT
    sft_ds = load_dataset("json", data_files=args.sft_data, split="train")
    sft_out = str(Path(args.out_dir).parent / "cloud-sft-ckpt")
    sft_trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=sft_out,
            num_train_epochs=args.sft_epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            learning_rate=2e-5,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
        ),
        train_dataset=sft_ds,
        processing_class=processor.tokenizer,
    )
    sft_trainer.train()

    # Stage 2: Adversarial Naturalness DPO
    if Path(args.dpo_data).exists():
        dpo_ds = load_dataset("json", data_files=args.dpo_data, split="train")
        dpo_out = str(Path(args.out_dir).parent / "cloud-dpo-ckpt")
        dpo_trainer = DPOTrainer(
            model=sft_trainer.model,
            args=DPOConfig(
                output_dir=dpo_out,
                beta=0.1,
                num_train_epochs=args.dpo_epochs,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=8,
                learning_rate=5e-6,
                bf16=True,
                logging_steps=10,
            ),
            train_dataset=dpo_ds,
            processing_class=processor.tokenizer,
        )
        dpo_trainer.train()
        final_model = dpo_trainer.model
    else:
        final_model = sft_trainer.model

    merged = final_model.merge_and_unload()
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_path)
    processor.save_pretrained(out_path)
    print(f"[CustomerVLM Cloud] Merged bf16 weights saved to {out_path}")
    print(f"Next on your Mac: {plan['post_export_mac_command']}")


if __name__ == "__main__":
    main()
