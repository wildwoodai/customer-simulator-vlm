"""
Download Pre-Trained CustomerVLM 4-bit MLX Weights From GitHub Releases.

Pulls sharded 4-bit Apple Silicon MLX weights (each shard < 1.8 GB) directly from
the public GitHub Release into `model/artifacts/customervlm-v2-mlx/` (or v1) and
verifies SHA-256 checksums before marking the local model ready.

Usage:
  uv run python scripts/download_model.py                      # Download CustomerVLM-v2 (Recommended)
  uv run python scripts/download_model.py --version v1         # Download CustomerVLM-v1
  uv run python scripts/download_model.py --repo owner/repo    # Override GitHub repo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = MODEL_ROOT / "artifacts"

DEFAULT_REPO = "wildwoodai/customer-simulator-vlm"
RELEASE_TAGS = {
    "v2": ("customervlm-v2-mlx", "v2.0.0"),
    "v1": ("customervlm-7b-mlx", "v1.0.0"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "CustomerVLM-Downloader/2.0"})
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = (done / total) * 100.0
                print(f"\r  {dest.name}: {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pre-trained CustomerVLM Apple Silicon MLX weights")
    parser.add_argument("--version", choices=["v2", "v1"], default="v2", help="Model version to download (default: v2)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository (owner/name)")
    parser.add_argument("--tag", default=None, help="Explicit GitHub Release tag override")
    args = parser.parse_args()

    target_folder_name, default_tag = RELEASE_TAGS[args.version]
    tag = args.tag or default_tag
    dest_dir = ARTIFACTS_DIR / target_folder_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://api.github.com/repos/{args.repo}/releases/tags/{tag}"
    print(f"[CustomerVLM] Fetching release manifest from {api_url} ...", flush=True)
    req = urllib.request.Request(api_url, headers={"User-Agent": "CustomerVLM-Downloader/2.0"})
    with urllib.request.urlopen(req) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    if not assets:
        raise SystemExit(f"No assets found on GitHub Release {args.repo}@{tag}.")

    checksums: dict[str, str] = {}
    asset_map = {a["name"]: a["browser_download_url"] for a in assets}

    if "SHA256SUMS.txt" in asset_map:
        sum_path = dest_dir / "SHA256SUMS.txt"
        _download_file(asset_map["SHA256SUMS.txt"], sum_path)
        for line in sum_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                checksums[parts[1].lstrip("*")] = parts[0].lower()

    for name, url in sorted(asset_map.items()):
        if name == "SHA256SUMS.txt":
            continue
        out_path = dest_dir / name
        if out_path.exists() and name in checksums and _sha256(out_path) == checksums[name]:
            print(f"  [skip] {name} already verified.", flush=True)
            continue
        _download_file(url, out_path)
        if name in checksums:
            actual = _sha256(out_path)
            if actual != checksums[name]:
                out_path.unlink(missing_ok=True)
                raise SystemExit(f"SHA-256 mismatch for {name}: expected {checksums[name]}, got {actual}")
            print(f"  [ok]   {name} SHA-256 verified.", flush=True)

    print(f"\n[CustomerVLM] Ready! Local MLX weights installed at:\n  {dest_dir}")


if __name__ == "__main__":
    main()
