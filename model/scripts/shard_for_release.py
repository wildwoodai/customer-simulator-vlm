"""
Re-shard an exported MLX model directory so every `.safetensors` file is strictly
under GitHub Releases' 2 GiB per-asset limit (target 1.6 GB max shard size),
preserving native `mlx_vlm.load()` compatibility and generating `SHA256SUMS.txt`.

Usage:
  uv run python scripts/shard_for_release.py --src artifacts/customervlm-v2-mlx --dst /tmp/release_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_mlx_dir(src_dir: Path, dst_dir: Path, max_shard_bytes: int = 1_650_000_000) -> dict[str, Any]:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer/config files cleanly
    weight_files = sorted(src_dir.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    for item in src_dir.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and item.name != "model.safetensors.index.json":
            shutil.copy2(item, dst_dir / item.name)

    # Load all tensors across existing safetensors files
    tensors: dict[str, mx.array] = {}
    for wf in weight_files:
        loaded = mx.load(str(wf))
        tensors.update(loaded)

    # Partition greedily into shards strictly below max_shard_bytes
    shards: list[dict[str, mx.array]] = []
    curr: dict[str, mx.array] = {}
    curr_bytes = 0
    total_bytes = 0

    for key in sorted(tensors.keys()):
        arr = tensors[key]
        nbytes = int(arr.nbytes)
        total_bytes += nbytes
        if curr and (curr_bytes + nbytes) > max_shard_bytes:
            shards.append(curr)
            curr = {}
            curr_bytes = 0
        curr[key] = arr
        curr_bytes += nbytes
    if curr:
        shards.append(curr)

    weight_map: dict[str, str] = {}
    n_shards = len(shards)
    shard_sizes: dict[str, int] = {}
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        out_p = dst_dir / fname
        mx.save_safetensors(str(out_p), shard_dict)
        shard_sizes[fname] = out_p.stat().st_size
        for k in shard_dict.keys():
            weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )

    # Generate SHA256SUMS.txt for every release asset
    sum_lines: list[str] = []
    for f in sorted(dst_dir.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS.txt":
            sum_lines.append(f"{_sha256(f)}  {f.name}")
    (dst_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    return {
        "src": str(src_dir),
        "dst": str(dst_dir),
        "num_shards": n_shards,
        "shard_sizes_mb": {k: round(v / 1e6, 1) for k, v in shard_sizes.items()},
        "total_assets": len(sum_lines) + 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard MLX model under 1.65 GB per file for GitHub Releases")
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--max-mb", type=int, default=1650)
    args = parser.parse_args()

    info = shard_mlx_dir(Path(args.src), Path(args.dst), max_shard_bytes=args.max_mb * 1_000_000)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
