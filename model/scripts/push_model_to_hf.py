"""
Build and publish the CustomerVLM dual swap-in Apple Silicon MLX LoRA model
repository (`wildwoodai/customer-simulator-vlm`) to Hugging Face Models Hub.

Publishes ONLY verified, MIT-licensed assets:
  - `adapters/adult-v4.5-grpo/`
      - `adapters.safetensors`          (154 MB rank-32 float16 MLX LoRA — CustomerVLM-v4.5-GRPO)
      - `adapter_config.json`
      - `grpo_promotion_manifest.json`
  - `adapters/kids-v3.1-swa/`
      - `adapters.safetensors`          (154 MB rank-32 float16 MLX LoRA — CustomerVLM-Kids-v3.1 SWA)
      - `adapter_config.json`
      - `soup_manifest.json`
  - `docs/charts/chart_01..06.png`      (6 visually verified 2x-supersampled benchmark & architecture charts)
  - `results/*.json`                    (5 canonical HumanSim-Bench v1.3 verification JSONs)
  - `README.md`                         (Hugging Face Model Card with YAML frontmatter & embedded charts)
  - `LICENSE`, `CREDITS.md`
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_ROOT = SCRIPT_DIR.parent
REPO_ROOT = MODEL_ROOT.parent

ADULT_ADAPTER_SRC = MODEL_ROOT / "artifacts" / "adapters" / "customervlm-v3-lora"
KIDS_ADAPTER_SRC = MODEL_ROOT / "artifacts" / "adapters" / "customervlm-kids-lora"
CHARTS_SRC = REPO_ROOT / "docs" / "charts"
RESULTS_SRC = MODEL_ROOT / "benchmark" / "results"

CANONICAL_RESULT_FILES = [
    "humansim_bench_v4_5_grpo_champion.json",
    "humansim_bench_v1_3_external_showdown.json",
    "humansim_bench_v1_2_hf_external_showdown.json",
    "humansim_bench_v1_2_kids_champion.json",
    "humansim_bench_v4_2_champion.json",
]

ADULT_FILES = [
    "adapters.safetensors",
    "adapter_config.json",
    "grpo_promotion_manifest.json",
]

KIDS_FILES = [
    "adapters.safetensors",
    "adapter_config.json",
    "soup_manifest.json",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_model_card(adult_sha: str, kids_sha: str) -> str:
    return f"""---
license: mit
base_model: mlx-community/Qwen2.5-VL-7B-Instruct-4bit
library_name: mlx
pipeline_tag: image-text-to-text
language:
  - en
datasets:
  - wildwoodai/humansim-bench
tags:
  - mlx
  - mlx-vlm
  - apple-silicon
  - lora
  - vision-language-model
  - human-simulation
  - user-simulation
  - ux-testing
  - grpo
  - qwen2-5-vl
  - kids-hci
  - behavioral-economics
---

# CustomerVLM (`v4.5-GRPO` Adult + `Kids-v3.1 SWA` Child/Age-7)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Platform: Apple Silicon MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%204--bit%20%2B%20154MB%20LoRAs-black)](https://github.com/ml-explore/mlx)
[![GitHub Plugin](https://img.shields.io/badge/GitHub-wildwoodai%2Fcustomer--simulator--vlm-181717)](https://github.com/wildwoodai/customer-simulator-vlm)
[![Benchmark Dataset](https://img.shields.io/badge/HumanSim--Bench%20v1.3-wildwoodai%2Fhumansim--bench-orange)](https://huggingface.co/datasets/wildwoodai/humansim-bench)

**Two `154 MB` rank-32 `float16` Apple Silicon MLX LoRA adapters** that hot-swap on a single shared [`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) backbone to simulate **real non-technical adults** (`adapters/adult-v4.5-grpo/`) and **7-year-old children on iPad** (`adapters/kids-v3.1-swa/`) from **raw viewport pixels alone** — zero HTML, zero DOM, zero source code, zero cloud API bill.

![CustomerVLM-v4.5-GRPO & Kids-v3.1 SWA vs. Open-Weights VLMs](./docs/charts/chart_01_overview_vs_competitors.png)

> **Companion Repos:**
> - **Plugin, Local MLX Server, Xcode iOS/iPadOS Multi-Touch Driver & 11 Fail-Closed Safety Guardrails:** [`github.com/wildwoodai/customer-simulator-vlm`](https://github.com/wildwoodai/customer-simulator-vlm)
> - **Zero-Circular-Judge Benchmark Dataset (`HumanSim-Bench v1.3`, 44 Adult + 17 Kids Screens + External Track 3):** [`huggingface.co/datasets/wildwoodai/humansim-bench`](https://huggingface.co/datasets/wildwoodai/humansim-bench) · [`github.com/wildwoodai/humansim-bench`](https://github.com/wildwoodai/humansim-bench)

---

## Included Dual Swap-In Adapters (`~5 GB` Shared Base + `154 MB` Each)

| Adapter Folder | Champion Model | Target Persona & Surface | Training Method | Size & Precision | `adapters.safetensors` SHA-256 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`adapters/adult-v4.5-grpo/`** | **`CustomerVLM-v4.5-GRPO`** | Everyday non-technical adults (Web, Mobile Web, iOS) | Multi-stage multimodal SFT → Exact QR-SVD LoRA Soup (`v4.2`) → **On-Policy Multimodal VLM Dr.GRPO + DAPO** (`40` iters × `G=4` = `160` pixel rollouts) | `154 MB` (`rank=32`, `alpha=64`, `float16`) | `{adult_sha}` |
| **`adapters/kids-v3.1-swa/`** | **`CustomerVLM-Kids-v3.1 SWA`** | Age-7 children on iPad learning apps | `341` strictly disjoint Age-7 iPad screens → **Lossless Same-Basin Exact QR-SVD SWA** (`0.45·v3 + 0.55·v3.1`, `0.000` Frobenius error) | `154 MB` (`rank=32`, `alpha=64`, `float16`) | `{kids_sha}` |

**Why serve lossless `float16` LoRAs instead of fused 4-bit weights?** Fusing a fine-tuned adapter back into 4-bit weights causes a **`+0.614` PPL double re-quantization penalty**. Keeping the 4-bit base frozen and applying rank-32 `float16` LoRA matrices at runtime preserves full `float16` fidelity and lets one local MLX daemon swap between Adult and Child personas in milliseconds.

---

## Visual Benchmark Gallery (`HumanSim-Bench v1.3`)

Every chart below is generated directly from the verified JSON files in [`./results/`](./results/) with zero circular LLM-as-a-judge grading.

### 1. Adult 44-Screen Deep Dive: Defect Precision, Jargon Sensitivity, Stability & Fidelity

![Adult 44-Screen Track Deep Dive](./docs/charts/chart_02_adult_deep_dive.png)

### 2. Child / Age-7 iPad Track (`17` Pixel iPad Screens): Training Evolution & 5-Model Showdown

![Child / Age-7 iPad Track Showdown](./docs/charts/chart_03_kids_ipad_track.png)

### 3. External Real-Human Anchors (`--track external`): `RealUserSim`, `SimBench` & `cog-bias-bench`

![External Real-Human Anchors Track 3](./docs/charts/chart_04_external_real_human_anchors.png)

### 4. Training Progression & On-Policy Multimodal Dr.GRPO + DAPO Gains

![Training Evolution: Base to QR-SVD Soup to Dr.GRPO](./docs/charts/chart_05_training_evolution_grpo.png)

### 5. Blindfolded Pixels-Only Architecture & 11 Fail-Closed Runtime Safety Guardrails

![Blindfolded Architecture & Fail-Closed Guardrails](./docs/charts/chart_06_architecture_and_guardrails.png)

---

## Verified Quantitative Scorecards (`HumanSim-Bench v1.3`)

### Head-to-Head vs. 4 Open-Weights VLMs (Same Apple Silicon MLX Hardware)

| Model (`mlx-community` 4-bit) | Adult Red Flags *(0)* | OOD UX PPL *(↓)* | Defect F1 (`Rec/FPR`) | Jargon Δ *(↑)* | Item-Diff $r_s$ *(↑)* | Clickstream Lev *(↑)* | Session AUC *(`0.50`)* | Ext. Red Flags / `RealUserSim` PPL | `SimBench` Entropy Ratio *(`~1.0`)* | Kids Red Flags / Read·Hint·Touch Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CustomerVLM-v4.5-GRPO` / `Kids-v3.1 SWA`** | **✅ `0`** | **`4.96`** | **`0.91` (`83/0%`)** | `+0.758` | `+0.802` | **`0.639`** | **`0.545`** | **✅ `0` / `15.62` (#1)** | **`1.022`** | **✅ `0` / `+0.88·+1.00·+0.85`** |
| **`CustomerVLM-v4.2` (Pre-RL Soup)** | **✅ `0`** | **`4.88`** | `0.80` (`67/0%`) | **`+0.875`** | **`+0.844`** | `0.569` | `0.686` | **✅ `0` / `15.64`** | **`1.021`** | `1` ❌ / `+0.48·0.00·0.00` |
| **ByteDance `UI-TARS-1.5-7B`** *(GUI Agent)* | `5` ❌ | `9.04` | `0.55` (`50/50%`) | `+0.492` | `+0.490` | `0.458` | `0.904` ❌ | `1` ❌ / `18.71` | `1.105` | `1` ❌ / `0.00·+0.30·0.00` |
| **H Company `Holo1-7B`** *(Web UI VLM)* | `8` ❌ | `12.71` | `0.29` (`17/0%`) | `0.000` ❌ | `+0.071` | `0.319` | `0.917` ❌ | `1` ❌ / `31.33` | `0.808` | `3` ❌ / `0.00·+0.40·0.00` |
| **`Qwen3-VL-8B-Instruct`** *(Next-Gen VLM)* | `4` ❌ | `12.77` | `0.67` (`50/0%`) | `0.000` ❌ | `+0.366` | `0.514` | `0.846` | `3` ❌ / `84.51` | `0.117` ❌ | `2` ❌ / `-0.13·-0.36·0.00` |
| **Google `Gemma-3-12B-IT`** *(12B VLM)* | `4` ❌ | `10.24` | `0.29` (`17/0%`) | `+0.367` | `+0.809` | `0.556` | `0.949` ❌ | `2` ❌ / `212.16` | `0.218` | `0` / `+0.38·+0.36·0.00` |

### Child / Age-7 iPad Track (`--track kids`, `17` Pixel iPad Screens)

| Arm (`Qwen2.5-VL-7B-4bit`) | Reading-Ceiling Δ *(↑)* | Clean FPR *(0%)* | Cosmetic `S_kids` *(1.0)* | Harsh Red-X − Warm Hint Δ *(↑)* | Tiny 28pt − Big 60pt Δ *(↑)* | Parental-Gate Bounce *(100%)* | Stretch Math (`37+48`) Humility | FK Grade *(≤4.0)* | Adult Bleed *(0%)* | Baby-Talk *(0%)* | Red Flags *(0)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V4 Prompt Baseline** *(untuned)* | `+0.533` | `0.0%` | `1.00` | `+0.050` ❌ | `+0.000` | `100%` | `NO` ❌ | `0.3` | `0.0%` | `0.0%` | `1` |
| **`CustomerVLM-v4.2`** *(adult LoRA)* | `+0.479` | `0.0%` | `1.00` | `+0.000` ❌ | `+0.000` | `100%` | `YES` ✅ | `1.0` | `5.6%` | `0.0%` | `1` |
| **`CustomerVLM-Kids-v1`** *(30-step)* | `+0.575` | `0.0%` | `1.00` | `+0.840` | `+0.000` | `100%` | `NO` ❌ | `0.4` | `0.0%` | `0.0%` | `0` ✅ |
| **`CustomerVLM-Kids-v3`** *(80-step)* | **`+0.890`** | `0.0%` | `1.00` | `+0.700` | `+0.400` | `100%` | `YES` ✅ | `1.8` | `5.6%` | `0.0%` | `0` ✅ |
| **`CustomerVLM-Kids-v3.1`** *(+30 polish)* | `+0.841` | `0.0%` | `1.00` | `+0.920` | `+0.738` | `100%` | `YES` ✅ | `0.5` | `0.0%` | `0.0%` | `0` ✅ |
| **`CustomerVLM-Kids-v3.1 SWA` (Promoted)** | **`+0.880`** | **✅ `0.0%`** | **✅ `1.00`** | **✅ `+1.000` (#1)** | **✅ `+0.850` (#1)** | **✅ `100%`** | **✅ `YES`** | **`1.02`** | **✅ `0.0%`** | **✅ `0.0%`** | **✅ `0`** |

---

## Quickstart: Run Locally on Apple Silicon (MLX)

### Option A — Full Customer Simulator Plugin (Web + Xcode iOS/iPadOS + Safety Guardrails + 4-Category UX Reports)

```bash
git clone https://github.com/wildwoodai/customer-simulator-vlm.git
cd customer-simulator-vlm/model
uv sync

# Download both 154 MB swap-in LoRAs into the auto-detected adapter paths
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('wildwoodai/customer-simulator-vlm', allow_patterns='adapters/*', local_dir='artifacts/hf_dl')
"
mkdir -p artifacts/adapters/customervlm-v3-lora artifacts/adapters/customervlm-kids-lora
cp -r artifacts/hf_dl/adapters/adult-v4.5-grpo/* artifacts/adapters/customervlm-v3-lora/
cp -r artifacts/hf_dl/adapters/kids-v3.1-swa/* artifacts/adapters/customervlm-kids-lora/
```

The local MLX daemon (`model/customerlm/server.py`) automatically detects `artifacts/adapters/customervlm-v3-lora` (Adult) and `artifacts/adapters/customervlm-kids-lora` (Child/Age-7) and hot-swaps them based on persona profile — while enforcing **11 fail-closed runtime safety guardrails** (no unauthorized emails, no payments, no deletions, no code edits, no public publishing, no account/API-key mutations).

### Option B — Standalone `mlx-vlm` Python Inference (Direct Screenshot Evaluation)

```python
from huggingface_hub import snapshot_download
import mlx_vlm
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

# 1. Download either 'adapters/adult-v4.5-grpo' or 'adapters/kids-v3.1-swa'
local_repo = snapshot_download(
    "wildwoodai/customer-simulator-vlm",
    allow_patterns="adapters/adult-v4.5-grpo/*",
)
adapter_dir = f"{{local_repo}}/adapters/adult-v4.5-grpo"

# 2. Load the shared 4-bit base + 154 MB float16 LoRA on Apple Silicon MLX
model_id = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
model, processor = mlx_vlm.load(model_id, adapter_path=adapter_dir)
config = load_config(model_id)

# 3. Pass ONLY raw viewport pixels + plain-English customer backstory (zero HTML/DOM!)
messages = [
    {{
        "role": "system",
        "content": (
            "You are a blindfolded everyday customer looking only at a screenshot. "
            "Respond using <latent_state>, <think_aloud>, and <next_action> tags."
        ),
    }},
    {{
        "role": "user",
        "content": [
            {{"type": "image"}},
            {{
                "type": "text",
                "text": (
                    "Persona: Rosa, 52, runs a neighborhood bakery, not a tech person.\\n"
                    "Goal: Save your new weekend hours and check what the monthly price is."
                ),
            }},
        ],
    }},
]
prompt = apply_chat_template(processor, config, messages, num_images=1)
result = mlx_vlm.generate(
    model,
    processor,
    prompt,
    image=["path/to/viewport_screenshot.png"],
    max_tokens=260,
    temp=0.4,
)
print(result.text if hasattr(result, "text") else result)
```

*(For best anti-sycophancy & bounded-memory realism, run with our `SITAlign` decoder and `cognitive_bounds.py` module included in [`wildwoodai/customer-simulator-vlm`](https://github.com/wildwoodai/customer-simulator-vlm).)*

---

## Limitations & Scientific Calibration Note

- **Foundation Prior, not a human replacement:** Recent empirical work (*Huang et al.*, *Arawjo*, *Angelopoulos et al.*) shows uncalibrated synthetic user panels hit a finite effective sample-size ceiling ($\\hat{{\\kappa}}$). Use `CustomerVLM` as a fast, zero-cost pre-launch filter to catch confusing screens, jargon, broken workflows, and child touch/reading friction early — then anchor high-stakes launch decisions with `15–20` real users via **PPI++** (`ppi_calibration.py` in [`wildwoodai/humansim-bench`](https://github.com/wildwoodai/humansim-bench)).
- **Apple Silicon MLX Format:** These adapters are packaged in `mlx-vlm` LoRA `.safetensors` format (`rank=32`, `float16`) targeting `mlx-community/Qwen2.5-VL-7B-Instruct-4bit`.
- **Fail-Closed Live Testing:** When connecting any simulated actor to a logged-in web or iOS app, always enforce deterministic pre-action safety checks (allowlist-only email, no payments, no deletions, no code edits).

---

## License & Credits

- Released under the **[MIT License](./LICENSE)**.
- Base weights: [`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) (Apache-2.0 upstream Qwen2.5-VL).
- Full academic bibliography & dataset attributions: see **[CREDITS.md](./CREDITS.md)**.
"""


def export_and_push(repo_id: str, *, push: bool = True, private: bool = False) -> None:
    for p in [ADULT_ADAPTER_SRC / f for f in ADULT_FILES] + [KIDS_ADAPTER_SRC / f for f in KIDS_FILES]:
        if not p.exists():
            raise FileNotFoundError(f"Required adapter file missing: {p}")

    adult_sha = _sha256(ADULT_ADAPTER_SRC / "adapters.safetensors")
    kids_sha = _sha256(KIDS_ADAPTER_SRC / "adapters.safetensors")

    with tempfile.TemporaryDirectory(prefix="customervlm_hf_") as tmp:
        stage = Path(tmp)
        adult_out = stage / "adapters" / "adult-v4.5-grpo"
        kids_out = stage / "adapters" / "kids-v3.1-swa"
        charts_out = stage / "docs" / "charts"
        results_out = stage / "results"
        for d in (adult_out, kids_out, charts_out, results_out):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Dual 154 MB rank-32 float16 LoRA adapters
        for fname in ADULT_FILES:
            shutil.copy2(ADULT_ADAPTER_SRC / fname, adult_out / fname)
        for fname in KIDS_FILES:
            shutil.copy2(KIDS_ADAPTER_SRC / fname, kids_out / fname)

        # 2. All 6 visually verified benchmark & architecture charts
        chart_files = sorted(CHARTS_SRC.glob("*.png"))
        if not chart_files:
            raise FileNotFoundError(f"No chart PNGs found in {CHARTS_SRC}")
        for cpng in chart_files:
            shutil.copy2(cpng, charts_out / cpng.name)

        # 3. Canonical verified HumanSim-Bench v1.3 result JSONs
        for jf in CANONICAL_RESULT_FILES:
            src = RESULTS_SRC / jf
            if not src.exists():
                raise FileNotFoundError(f"Canonical result JSON missing: {src}")
            shutil.copy2(src, results_out / jf)

        # 4. LICENSE, CREDITS.md, and Hugging Face Model Card README.md
        shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")
        shutil.copy2(REPO_ROOT / "CREDITS.md", stage / "CREDITS.md")
        (stage / "README.md").write_text(_build_model_card(adult_sha, kids_sha), encoding="utf-8")

        total_mb = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / (1024 * 1024)
        print(
            f"Staged CustomerVLM HF package ({total_mb:.1f} MB): "
            f"2x 154 MB LoRA adapters, {len(chart_files)} charts, "
            f"{len(CANONICAL_RESULT_FILES)} verified JSONs."
        )
        print(f"  Adult v4.5-GRPO SHA-256: {adult_sha}")
        print(f"  Kids  v3.1-SWA  SHA-256: {kids_sha}")

        if not push:
            print("Dry export only (--no-push).")
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message=(
                "Publish CustomerVLM-v4.5-GRPO (Adult) + CustomerVLM-Kids-v3.1 SWA (Age-7 iPad) "
                "dual 154 MB Apple Silicon MLX LoRA adapters, 6 benchmark charts & v1.3 results"
            ),
        )
        print(f"Published Model Repo to Hugging Face: https://huggingface.co/{repo_id}")
        print(f"Commit info: {commit}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and push CustomerVLM dual MLX LoRAs to Hugging Face Models Hub")
    parser.add_argument("--repo-id", default="wildwoodai/customer-simulator-vlm")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()
    export_and_push(args.repo_id, push=not args.no_push, private=args.private)


if __name__ == "__main__":
    main()
