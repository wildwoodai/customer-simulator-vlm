"""
Exact QR-SVD LoRA Model Soup (Wortsman et al., ICML 2022; Ilharco et al., ICLR 2023)
for Apple Silicon MLX Qwen2.5-VL LoRA Adapters.

Unlike naive elementwise averaging of A and B matrices (which introduces spurious
cross-terms B_i @ A_j != 0), this computes the EXACT convex combination in weight space:

    Delta_W_soup = sum_k w_k * (scale_k * A_k @ B_k)

using fast exact thin-QR + tiny-(Kr x Kr) SVD factorization:
  1. Stack A_cat = [sqrt(w_k * scale_k / scale_out) * A_k]  (d_in x K*r)
     Stack B_cat = [sqrt(w_k * scale_k / scale_out) * B_k]  (K*r x d_out)
  2. Either emit exact lossless rank-(K*r) LoRA (`--out-rank 0`), OR factorize via
     thin QR: A_cat = Q_a R_a, B_cat^T = Q_b R_b, SVD(R_a @ R_b^T) = U S V^T,
     keeping top-r_out singular vectors:
       A_out = Q_a @ U[:, :r] * sqrt(S[:r])
       B_out = (sqrt(S[:r])[:, None] * V[:r, :]) @ Q_b^T
  3. Verifies spectral energy retained and exact scale preservation.

Usage:
  uv run python train/lora_soup.py \
    --adapters artifacts/adapters/sft_v3_5:0.30 \
               artifacts/adapters/sft_v3_7:0.30 \
               artifacts/adapters/sft_v3_8:0.40 \
    --out artifacts/adapters/soup_v3_9 \
    --out-rank 32
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


def _resolve_adapter_files(spec: str) -> tuple[Path, Path, float]:
    """Parse '<dir_or_safetensors>:<weight>' into (config_path, weights_path, weight)."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be '<path>:<weight>', got {spec!r}")
    path_str, w_str = spec.rsplit(":", 1)
    weight = float(w_str)
    p = Path(path_str)
    if p.is_dir():
        cfg_p = p / "adapter_config.json"
        w_p = p / "adapters.safetensors"
    else:
        w_p = p
        cfg_p = p.parent / "adapter_config.json"
    if not cfg_p.exists() or not w_p.exists():
        raise FileNotFoundError(f"Missing adapter files for {spec!r}: cfg={cfg_p}, weights={w_p}")
    return cfg_p, w_p, weight


def build_lora_soup(
    specs: list[str],
    out_dir: Path,
    *,
    out_rank: int = 0,
    dtype_name: str = "float16",
    normalize_weights: bool = True,
) -> dict[str, Any]:
    parsed = [_resolve_adapter_files(s) for s in specs]
    total_w = sum(w for _, _, w in parsed)
    if total_w <= 0:
        raise ValueError("Sum of positive weights must be > 0")
    if normalize_weights:
        parsed = [(c, wp, w / total_w) for c, wp, w in parsed]

    configs = [json.loads(c.read_text(encoding="utf-8")) for c, _, _ in parsed]
    base_cfg = json.loads(json.dumps(configs[0]))
    scale_out = float(base_cfg["lora_parameters"]["scale"])
    keys_ref = set(base_cfg["lora_parameters"]["keys"])

    for idx, cfg in enumerate(configs[1:], start=1):
        if set(cfg["lora_parameters"]["keys"]) != keys_ref:
            raise ValueError(f"Adapter #{idx} target module keys differ from adapter #0!")

    loaded_weights = [mx.load(str(wp)) for _, wp, _ in parsed]
    scales = [float(cfg["lora_parameters"]["scale"]) for cfg in configs]
    ranks = [int(cfg["lora_parameters"]["rank"]) for cfg in configs]
    total_rank = sum(ranks)
    target_rank = total_rank if out_rank <= 0 or out_rank >= total_rank else out_rank

    all_tensor_keys = sorted(loaded_weights[0].keys())
    prefixes = sorted({k[:-len(".lora_a")] for k in all_tensor_keys if k.endswith(".lora_a")})
    out_dtype = mx.float16 if dtype_name == "float16" else (mx.bfloat16 if dtype_name == "bfloat16" else mx.float32)

    out_tensors: dict[str, mx.array] = {}
    energies: list[float] = []
    max_rel_errs: list[float] = []

    for pref in prefixes:
        ka = f"{pref}.lora_a"
        kb = f"{pref}.lora_b"
        a_blocks: list[np.ndarray] = []
        b_blocks: list[np.ndarray] = []
        for idx, (_, _, w) in enumerate(parsed):
            # Support signed task-arithmetic weights too (sign placed on B)
            eff = w * (scales[idx] / scale_out)
            mag = math.sqrt(abs(eff))
            sgn = 1.0 if eff >= 0 else -1.0
            a_np = np.array(loaded_weights[idx][ka].astype(mx.float32), dtype=np.float32)
            b_np = np.array(loaded_weights[idx][kb].astype(mx.float32), dtype=np.float32)
            a_blocks.append(a_np * mag)
            b_blocks.append(b_np * (sgn * mag))

        a_cat = np.concatenate(a_blocks, axis=1)  # (d_in, total_rank)
        b_cat = np.concatenate(b_blocks, axis=0)  # (total_rank, d_out)

        if target_rank == total_rank:
            a_final = a_cat
            b_final = b_cat
            energies.append(1.0)
            max_rel_errs.append(0.0)
        else:
            # Fast exact thin-QR + tiny (total_rank x total_rank) SVD
            qa, ra = np.linalg.qr(a_cat, mode="reduced")        # (d_in, R), (R, R)
            qb, rb = np.linalg.qr(b_cat.T, mode="reduced")      # (d_out, R), (R, R)
            core = ra @ rb.T                                     # (R, R)
            u, s, vt = np.linalg.svd(core, full_matrices=False)
            total_e = float(np.sum(s ** 2))
            kept_e = float(np.sum(s[:target_rank] ** 2))
            energies.append(kept_e / max(1e-12, total_e))
            max_rel_errs.append(math.sqrt(max(0.0, 1.0 - kept_e / max(1e-12, total_e))))

            s_sqrt = np.sqrt(np.maximum(0.0, s[:target_rank]))
            a_final = (qa @ u[:, :target_rank]) * s_sqrt[None, :]
            b_final = (s_sqrt[:, None] * vt[:target_rank, :]) @ qb.T

        out_tensors[ka] = mx.array(a_final).astype(out_dtype)
        out_tensors[kb] = mx.array(b_final).astype(out_dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["lora_parameters"]["rank"] = int(target_rank)
    base_cfg["lora_parameters"]["scale"] = float(scale_out)
    (out_dir / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), out_tensors)

    manifest = {
        "method": "exact_lora_model_soup_qr_svd",
        "out_dir": str(out_dir),
        "out_rank": target_rank,
        "exact_lossless_rank": target_rank == total_rank,
        "scale": scale_out,
        "dtype": dtype_name,
        "num_layers_merged": len(prefixes),
        "mean_spectral_energy_retained": round(float(np.mean(energies)), 6),
        "min_spectral_energy_retained": round(float(np.min(energies)), 6),
        "mean_frobenius_rel_err": round(float(np.mean(max_rel_errs)), 6),
        "ingredients": [
            {"weights_path": str(wp), "normalized_weight": round(w, 4), "rank": ranks[i]}
            for i, (_, wp, w) in enumerate(parsed)
        ],
        "adapter_size_mb": round((out_dir / "adapters.safetensors").stat().st_size / (1024 * 1024), 1),
    }
    (out_dir / "soup_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Exact QR-SVD LoRA Model Soup for MLX Qwen2.5-VL")
    parser.add_argument("--adapters", nargs="+", required=True, help="List of '<path>:<weight>' specs")
    parser.add_argument("--out", required=True, help="Output adapter directory")
    parser.add_argument("--out-rank", type=int, default=0, help="Target LoRA rank (0 = exact lossless K*r)")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    manifest = build_lora_soup(
        args.adapters,
        Path(args.out),
        out_rank=args.out_rank,
        dtype_name=args.dtype,
        normalize_weights=not args.no_normalize,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
