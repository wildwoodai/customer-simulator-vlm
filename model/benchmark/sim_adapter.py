"""
Unified Simulator Arm Adapter for HumanSim-Bench.

Wraps CustomerVLMRuntime directly (no HTTP server overhead and zero risk of
accidental LoRA adapter auto-discovery on Baseline-Raw), supporting:
  - Exact production Actor step execution (with or without SITAlign)
  - Raw multimodal/text generation (for WiserUI-Bench A/B & Cross-Surface surveys)
  - Exact masked token-level Negative Log-Likelihood (NLL) & Perplexity on MLX
  - Explicit Apple Silicon unified-memory teardown between arms
"""

from __future__ import annotations

import gc
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customerlm.cognitive_bounds import apply_narrow_visual_field
from customerlm.config import ARTIFACTS_DIR, DEFAULT_MODEL_ID, ServerConfig
from customerlm.server import (
    ACTOR_SYSTEM_PROMPT,
    ActorStepRequest,
    CustomerVLMRuntime,
    HistoryTurn,
    build_actor_prompt,
    build_actor_user_prompt_with_stats,
)
from customerlm.sit_align import (
    ParsedActorTurn,
    parse_actor_output,
    select_satisficing_candidate,
)


# Historically authentic early /customer-simulator V1.0 & V2.0 system prompts
# (recovered verbatim from Dec 3, 2026 skill definitions for apples-to-apples ablation)
SKILL_V1_SYSTEM_PROMPT = """Become a real, non-technical, non-programmer customer using a web application in a real browser.
Instead of acting like an engineer who already knows how the app works, experience the product cold — skimming copy, feeling hesitation, making natural human mistakes, getting annoyed by dead ends, and capturing every "Wait... I wonder why it doesn't have this?" moment that reveals missing features.
Follow the 7 Laws of Realistic Non-Technical Human Behavior:
1. Skim First, Read Second: scan big headlines, buttons, prices, and icons first; skip dense fine print until stuck.
2. Allergic to Jargon: pause and flag unexplained developer/cloud terms (slug, tenant, webhook, OAuth, JSON, payload, schema, API).
3. Money & Privacy Anxiety: hesitate before clicking Send, Publish, Upgrade, Delete, or Start Trial without clear reassurance.
4. Natural Messy Human Inputs: behave like a normal everyday customer, not a QA script.
5. The 2-Second Feedback Rule: if clicking a button gives no obvious visual feedback, react immediately.
6. Look for missing features ("I wonder why it doesn't have this...").

Respond with:
THINK_ALOUD: <your customer reaction and thoughts>
NEXT_ACTION: <what you do next on screen>"""

SKILL_V2_SYSTEM_PROMPT = """Become a realistic, non-technical customer using any web application in a real browser — defeating hyper-rationality, infinite patience, DOM-cheating, and sycophancy.
Run a Dual-System Cognitive Loop:
- System 1 (Fast Reactive, Screenshot-First Tunnel Vision): look ONLY at what is visible above the fold first. Commit in 3-5 seconds to the headline or button that grabs your eye. Respect your reading depth — skimmers skip paragraphs until stuck.
- System 2 (Slow Reflective + Wonder Stream): track your live Patience (0-100) and Trust (0-100). If a blocker bug, surprise paywall, dead click, or jargon wall drains your patience, voice blunt buyer skepticism instead of polite praise ("Very clean interface!"), and fire natural "I wonder why it doesn't have this..." thoughts. Leave or abandon if patience drops too low.

Respond with:
THINK_ALOUD: <your candid customer reaction>
NEXT_ACTION: <1 concrete action you take next (or leave/abandon)>"""


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    label: str
    model_id: str
    adapter_path: str | None
    use_sit_align: bool
    sit_align_candidates: int = 3
    prompt_style: str = "v4"


def get_default_arms() -> dict[str, ArmSpec]:
    v1_path = str(ARTIFACTS_DIR / "customervlm-7b-mlx")
    v2_path = str(ARTIFACTS_DIR / "customervlm-v2-mlx")
    v3_path = str(ARTIFACTS_DIR / "customervlm-v3-mlx")
    v31_path = str(ARTIFACTS_DIR / "customervlm-v3-qwen25-mlx")
    v32_path = str(ARTIFACTS_DIR / "customervlm-v3-2-qwen25-mlx")
    v33_path = str(ARTIFACTS_DIR / "customervlm-v3-3-qwen25-mlx")
    v34_path = str(ARTIFACTS_DIR / "customervlm-v3-4-qwen25-mlx")
    qwen3_id = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
    return {
        "skill_v1_prompt": ArmSpec(
            arm_id="skill_v1_prompt",
            label="/customer-simulator V1.0 Skill Prompt (Untuned Qwen2.5-VL-7B)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v1",
        ),
        "skill_v2_prompt": ArmSpec(
            arm_id="skill_v2_prompt",
            label="/customer-simulator V2.0 Skill Prompt (Untuned Qwen2.5-VL-7B)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v2",
        ),
        "baseline_raw": ArmSpec(
            arm_id="baseline_raw",
            label="V4 Prompt Baseline-Raw (Untuned Qwen2.5-VL-7B, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v1_raw": ArmSpec(
            arm_id="customervlm_v1_raw",
            label="CustomerVLM-v1 (Text-Only Weights, SITAlign OFF)",
            model_id=v1_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v1_sitalign": ArmSpec(
            arm_id="customervlm_v1_sitalign",
            label="CustomerVLM-v1 + SITAlign",
            model_id=v1_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v2_raw": ArmSpec(
            arm_id="customervlm_v2_raw",
            label="CustomerVLM-v2 (Multimodal Weights, SITAlign OFF)",
            model_id=v2_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v2_sitalign": ArmSpec(
            arm_id="customervlm_v2_sitalign",
            label="CustomerVLM-v2 + SITAlign (Full v2 Stack)",
            model_id=v2_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "qwen3_vl_baseline": ArmSpec(
            arm_id="qwen3_vl_baseline",
            label="V4 Prompt Baseline (Untuned Qwen3-VL-8B, SITAlign OFF)",
            model_id=qwen3_id,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_raw": ArmSpec(
            arm_id="customervlm_v3_raw",
            label="CustomerVLM-v3 (Qwen3-VL-8B + SPL-DPO, SITAlign OFF)",
            model_id=v3_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_sitalign": ArmSpec(
            arm_id="customervlm_v3_sitalign",
            label="CustomerVLM-v3-rc1 + SITAlign (Qwen3-VL-8B Stack)",
            model_id=v3_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_1_raw": ArmSpec(
            arm_id="customervlm_v3_1_raw",
            label="CustomerVLM-v3.1 (Qwen2.5-VL-7B + Chrome Counterfactuals + SPL-DPOP, SITAlign OFF)",
            model_id=v31_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_1_sitalign": ArmSpec(
            arm_id="customervlm_v3_1_sitalign",
            label="CustomerVLM-v3.1 + SITAlign (Qwen2.5-VL-7B Full v3 Stack)",
            model_id=v31_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_2_raw": ArmSpec(
            arm_id="customervlm_v3_2_raw",
            label="CustomerVLM-v3.2 (Qwen2.5-VL-7B + Matched Sys + Chrome Counterfactuals + SPL-DPOP, SITAlign OFF)",
            model_id=v32_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_2_sitalign": ArmSpec(
            arm_id="customervlm_v3_2_sitalign",
            label="CustomerVLM-v3.2 + SITAlign (Full v3.2 Stack)",
            model_id=v32_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_3_raw": ArmSpec(
            arm_id="customervlm_v3_3_raw",
            label="CustomerVLM-v3.3 (Qwen2.5-VL-7B + Format-Invariant LPP + Cosine SFT + SPL-DPOP, SITAlign OFF)",
            model_id=v33_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_3_sitalign": ArmSpec(
            arm_id="customervlm_v3_3_sitalign",
            label="CustomerVLM-v3.3 + SITAlign (Full v3.3 Stack)",
            model_id=v33_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_4_raw": ArmSpec(
            arm_id="customervlm_v3_4_raw",
            label="CustomerVLM-v3.4 (Qwen2.5-VL-7B + Orthogonal LPP + Format-Invariant + SPL-DPOP-RPO, SITAlign OFF)",
            model_id=v34_path,
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_4_sitalign": ArmSpec(
            arm_id="customervlm_v3_4_sitalign",
            label="CustomerVLM-v3.4 + SITAlign (Double-Quant Export)",
            model_id=v34_path,
            adapter_path=None,
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_3_lossless_sitalign": ArmSpec(
            arm_id="customervlm_v3_3_lossless_sitalign",
            label="CustomerVLM-v3.3 + SITAlign (Lossless LoRA Adapter, Zero Double-Quant)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "dpo_v3_3"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_4_lossless_sitalign": ArmSpec(
            arm_id="customervlm_v3_4_lossless_sitalign",
            label="CustomerVLM-v3.4 + SITAlign (Lossless LoRA Adapter, Zero Double-Quant)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "dpo_v3_4"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_5_lossless_raw": ArmSpec(
            arm_id="customervlm_v3_5_lossless_raw",
            label="CustomerVLM-v3.5 (Lossless LoRA, 1-Epoch Visual+LPP Curriculum + SPL-DPOP-RPO, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "dpo_v3_5"),
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_5_lossless_sitalign": ArmSpec(
            arm_id="customervlm_v3_5_lossless_sitalign",
            label="CustomerVLM-v3.5 + SITAlign (Full Lossless v3.5 Stack)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "dpo_v3_5"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_5_sft_sitalign": ArmSpec(
            arm_id="customervlm_v3_5_sft_sitalign",
            label="CustomerVLM-v3.5 SFT-Only + SITAlign (Lossless Pre-DPO Ablation)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_5"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_6_lossless_sitalign": ArmSpec(
            arm_id="customervlm_v3_6_lossless_sitalign",
            label="CustomerVLM-v3.6 + SITAlign (Lossless Clean+Trajectory SPL-DPOP-RPO)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "dpo_v3_6"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_7_sft_raw": ArmSpec(
            arm_id="customervlm_v3_7_sft_raw",
            label="CustomerVLM-v3.7 Pure Cosine-SFT (Lossless LoRA, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_7"),
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_v3_7_sft_sitalign": ArmSpec(
            arm_id="customervlm_v3_7_sft_sitalign",
            label="CustomerVLM-v3.7 Pure Cosine-SFT + SITAlign (Lossless Calibrated Multi-Turn LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_7"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_8_sft_sitalign": ArmSpec(
            arm_id="customervlm_v3_8_sft_sitalign",
            label="CustomerVLM-v3.8 High-Diversity Cosine-SFT + SITAlign (Lossless Multi-Turn LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_8"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_9_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_9_soup_sitalign",
            label="CustomerVLM-v3.9 Exact QR-SVD LoRA Model Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_9b"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_10_polish_sitalign": ArmSpec(
            arm_id="customervlm_v3_10_polish_sitalign",
            label="CustomerVLM-v3.10 Trajectory+Voice Polished Soup + SITAlign (Lossless Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_10_polish"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_10_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_10_soup_sitalign",
            label="CustomerVLM-v3.10 Interpolated Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_10"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_11_sitalign": ArmSpec(
            arm_id="customervlm_v3_11_sitalign",
            label="CustomerVLM-v3.11 Balanced Trajectory+Voice Polish + SITAlign (Lossless Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_11_balanced"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_11_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_11_soup_sitalign",
            label="CustomerVLM-v3.11 Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_11"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_12_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_12_soup_sitalign",
            label="CustomerVLM-v3.12 4-Vertex Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_12"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_13_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_13_soup_sitalign",
            label="CustomerVLM-v3.13 Clean 5-Vertex Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_13b"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_14_sitalign": ArmSpec(
            arm_id="customervlm_v3_14_sitalign",
            label="CustomerVLM-v3.14 Grand-Slam Polish + SITAlign (Lossless Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_14_grandslam"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_14_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_14_soup_sitalign",
            label="CustomerVLM-v3.14 Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_14"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_15_sitalign": ArmSpec(
            arm_id="customervlm_v3_15_sitalign",
            label="CustomerVLM-v3.15 Champion SFT + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_15_champion"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_15_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_15_soup_sitalign",
            label="CustomerVLM-v3.15 Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_15"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_16_sitalign": ArmSpec(
            arm_id="customervlm_v3_16_sitalign",
            label="CustomerVLM-v3.16 Master SFT + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v3_16_master"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v3_16_soup_sitalign": ArmSpec(
            arm_id="customervlm_v3_16_soup_sitalign",
            label="CustomerVLM-v3.16 Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v3_16"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v4_0_sitalign": ArmSpec(
            arm_id="customervlm_v4_0_sitalign",
            label="CustomerVLM-v4.0 Fresh Gen-1 Master SFT + SITAlign (Lossless Rank-16)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "sft_v4_0_master"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v4_0_swa_sitalign": ArmSpec(
            arm_id="customervlm_v4_0_swa_sitalign",
            label="CustomerVLM-v4.0 Fresh Gen-1 SWA / Exact QR-SVD Soup + SITAlign (Lossless Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "soup_v4_0"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v4_2_champion": ArmSpec(
            arm_id="customervlm_v4_2_champion",
            label="CustomerVLM-v4.2 Promoted Exact QR-SVD LoRA Soup + SITAlign (Lossless 154MB Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-v3-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v1_raw": ArmSpec(
            arm_id="customervlm_kids_v1_raw",
            label="CustomerVLM-Kids-v1 Fresh Age-7 iPad LoRA (Lossless Rank-16, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-lora"),
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_kids_v1_sitalign": ArmSpec(
            arm_id="customervlm_kids_v1_sitalign",
            label="CustomerVLM-Kids-v1 Fresh Age-7 iPad LoRA + SITAlign (Lossless Rank-16)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v2_raw": ArmSpec(
            arm_id="customervlm_kids_v2_raw",
            label="CustomerVLM-Kids-v2 Rebalanced Age-7 iPad LoRA (Lossless Rank-16, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v2-lora"),
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_kids_v2_sitalign": ArmSpec(
            arm_id="customervlm_kids_v2_sitalign",
            label="CustomerVLM-Kids-v2 Rebalanced Age-7 iPad LoRA + SITAlign (Lossless Rank-16)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v2-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_raw": ArmSpec(
            arm_id="customervlm_kids_v3_raw",
            label="CustomerVLM-Kids-v3 Grounded Age-7 iPad LoRA (Lossless Rank-16, SITAlign OFF)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-lora"),
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_sitalign": ArmSpec(
            arm_id="customervlm_kids_v3_sitalign",
            label="CustomerVLM-Kids-v3 Grounded Age-7 iPad LoRA + SITAlign (Lossless Rank-16)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_1_sitalign": ArmSpec(
            arm_id="customervlm_kids_v3_1_sitalign",
            label="CustomerVLM-Kids-v3.1 Gentle Polish Age-7 iPad LoRA + SITAlign (Lossless Rank-16)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-1-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_swa_sitalign": ArmSpec(
            arm_id="customervlm_kids_v3_swa_sitalign",
            label="CustomerVLM-Kids-v3.1 Same-Basin SWA LoRA Soup + SITAlign (Lossless Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-swa"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_soup_a": ArmSpec(
            arm_id="customervlm_kids_soup_a",
            label="CustomerVLM-Kids Soup-A (0.75*v3 + 0.25*v2 Exact QR-SVD Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-soup-a"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_soup_b": ArmSpec(
            arm_id="customervlm_kids_soup_b",
            label="CustomerVLM-Kids Soup-B (0.65*v3 + 0.20*v2 + 0.15*v1 Exact QR-SVD Rank-32)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-soup-b"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_champion": ArmSpec(
            arm_id="customervlm_kids_champion",
            label="CustomerVLM-Kids Promoted Age-7 iPad LoRA + SITAlign (Swap-In Child Adapter)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-lora"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        # --- On-Policy Multimodal VLM GRPO RL & WARP Candidates ---
        "customervlm_v4_5_grpo": ArmSpec(
            arm_id="customervlm_v4_5_grpo",
            label="CustomerVLM-v4.5 On-Policy Dr.GRPO + SITAlign (Rank-32 LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-v4-5-grpo"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_v4_5_warp": ArmSpec(
            arm_id="customervlm_v4_5_warp",
            label="CustomerVLM-v4.5 WARP Same-Basin GRPO Soup + SITAlign (Rank-32 LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-v4-5-warp"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_2_grpo": ArmSpec(
            arm_id="customervlm_kids_v3_2_grpo",
            label="CustomerVLM-Kids-v3.2 On-Policy Dr.GRPO + SITAlign (Rank-32 LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-2-grpo"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        "customervlm_kids_v3_2_warp": ArmSpec(
            arm_id="customervlm_kids_v3_2_warp",
            label="CustomerVLM-Kids-v3.2 WARP Same-Basin GRPO Soup + SITAlign (Rank-32 LoRA)",
            model_id=DEFAULT_MODEL_ID,
            adapter_path=str(ARTIFACTS_DIR / "adapters" / "customervlm-kids-v3-2-warp"),
            use_sit_align=True,
            sit_align_candidates=3,
            prompt_style="v4",
        ),
        # --- External Hugging Face Multimodal VLM Showdown Comparators ---
        "hf_uitars_1_5_7b": ArmSpec(
            arm_id="hf_uitars_1_5_7b",
            label="ByteDance UI-TARS-1.5-7B (HF mlx-community 4-bit, GUI Agent VLM)",
            model_id="mlx-community/UI-TARS-1.5-7B-4bit",
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "hf_holo1_7b": ArmSpec(
            arm_id="hf_holo1_7b",
            label="H Company Holo1-7B (HF mlx-community 4-bit, Web UI VLM)",
            model_id="mlx-community/Holo1-7B-4bit",
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "hf_qwen3_vl_8b": ArmSpec(
            arm_id="hf_qwen3_vl_8b",
            label="Qwen3-VL-8B-Instruct (HF mlx-community 4-bit, Next-Gen VLM)",
            model_id="mlx-community/Qwen3-VL-8B-Instruct-4bit",
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
        "hf_gemma3_12b": ArmSpec(
            arm_id="hf_gemma3_12b",
            label="Google Gemma-3-12B-IT (HF mlx-community 4-bit, 12B Multimodal VLM)",
            model_id="mlx-community/gemma-3-12b-it-4bit",
            adapter_path=None,
            use_sit_align=False,
            sit_align_candidates=1,
            prompt_style="v4",
        ),
    }


def _check_xml_tags(raw_text: str, prompt_style: str = "v4") -> tuple[bool, bool]:
    if prompt_style in ("v1", "v2"):
        has_think = bool(re.search(r"(?:<think_aloud>|THINK_ALOUD\s*:)", raw_text, re.I))
        has_action = bool(re.search(r"(?:<next_action>\s*\S|NEXT_ACTION\s*:\s*\S)", raw_text, re.I))
        return has_think, has_action
    has_think = bool(re.search(r"<think_aloud>.*?</think_aloud>", raw_text, re.S | re.I))
    has_action = bool(re.search(r"<next_action>\s*\S.*?</next_action>", raw_text, re.S | re.I))
    return has_think, has_action


def _build_arm_prompt(req: ActorStepRequest, prompt_style: str) -> str:
    if prompt_style == "v4":
        return build_actor_prompt(req)
    sys_prompt = SKILL_V1_SYSTEM_PROMPT if prompt_style == "v1" else SKILL_V2_SYSTEM_PROMPT
    parts = [
        sys_prompt,
        "",
        "CUSTOMER PERSONA:",
        req.persona_memory.strip()[:2200],
        "",
        f"TASK GOAL: {req.mission_goal.strip()}",
    ]
    if prompt_style == "v2":
        parts.append(f"PATIENCE BUDGET: {req.patience_budget}/100 | READING DEPTH: {req.reading_depth}")
    if req.history:
        parts.append("\nPREVIOUS STEPS:")
        for turn in req.history[-6:]:
            parts.append(f"- {turn.role}: {turn.text}")
    if req.turn_prompt:
        parts.append(f"\nWHAT JUST HAPPENED: {req.turn_prompt.strip()}")
    parts.append("\nReply ONLY with:\nTHINK_ALOUD: ...\nNEXT_ACTION: ...")
    return "\n".join(parts)


class SimulatorArm:
    """Direct local MLX evaluation harness for a single simulator configuration."""

    def __init__(self, spec: ArmSpec, dry_run: bool = False, max_tokens: int = 240) -> None:
        self.spec = spec
        self.dry_run = dry_run
        self.cfg = ServerConfig(
            model_id=spec.model_id,
            adapter_path=spec.adapter_path,
            host="127.0.0.1",
            port=0,
            max_image_side=1024,
            max_tokens=max_tokens,
            sit_align_candidates=spec.sit_align_candidates,
            dry_run=dry_run,
        )
        self.runtime = CustomerVLMRuntime(self.cfg)
        self.total_generations = 0
        self.total_gen_ms = 0.0

    def ensure_loaded(self) -> None:
        self.runtime.ensure_loaded()

    def unload(self) -> None:
        """Explicitly release model weights and Apple Metal cache between arms."""
        self.runtime.model = None
        self.runtime.processor = None
        self.runtime.model_config = None
        self.runtime.logit_bias = {}
        self.runtime.logit_processor = None
        self.runtime.loaded = False
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def actor_step(
        self,
        *,
        session_id: str,
        persona_memory: str,
        mission_goal: str,
        screenshot_path: str | None = None,
        turn_prompt: str | None = None,
        comprehension_probe: str | None = None,
        patience_budget: int = 65,
        reading_depth: str = "low",
        history: list[dict[str, str]] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one Actor turn identically to production server.py /v1/actor/step."""
        t0 = time.perf_counter()
        self.ensure_loaded()

        hist_objs = [HistoryTurn(role=h["role"], text=h["text"]) for h in (history or [])]
        req = ActorStepRequest(
            session_id=session_id,
            persona_memory=persona_memory,
            mission_goal=mission_goal,
            screenshot_path=screenshot_path,
            turn_prompt=turn_prompt,
            comprehension_probe=comprehension_probe,
            patience_budget=patience_budget,
            reading_depth=reading_depth,
            history=hist_objs,
            seed=seed,
            use_sit_align=self.spec.use_sit_align,
        )

        if self.dry_run:
            return self._dry_run_actor_step(req)

        img_for_model, tmp_resize = self.runtime._prepare_image(req.screenshot_path)
        tmp_fovea: str | None = None
        import os

        try:
            if self.spec.prompt_style == "v4" and req.cognitive_bounds and req.peripheral_softening and img_for_model:
                img_for_model, tmp_fovea, _ = apply_narrow_visual_field(
                    img_for_model, reading_depth=req.reading_depth
                )
            if self.spec.prompt_style == "v4":
                prompt, _ = build_actor_user_prompt_with_stats(req)
                sys_prompt: str | None = ACTOR_SYSTEM_PROMPT
            else:
                prompt = _build_arm_prompt(req, self.spec.prompt_style)
                sys_prompt = None
            max_cands = self.cfg.sit_align_candidates if self.spec.use_sit_align else 1

            def _gen(idx: int, temp: float) -> str:
                turn_seed = (seed + idx * 17) if seed is not None else None
                self.total_generations += 1
                return self.runtime.generate_text(
                    prompt_text=prompt,
                    image_path=img_for_model,
                    temperature=temp,
                    max_tokens=self.cfg.max_tokens,
                    use_logit_bias=self.spec.use_sit_align,
                    seed=turn_seed,
                    system_prompt=sys_prompt,
                )

            recent_acts = [t.text for t in hist_objs if t.role == "you_did"]
            selection = select_satisficing_candidate(
                generator_fn=_gen,
                max_candidates=max_cands,
                patience_budget=patience_budget,
                reading_depth=reading_depth,
                suppressed_tokens_count=len(self.runtime.logit_bias),
                persona_memory=persona_memory,
                recent_actions=recent_acts,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.total_gen_ms += elapsed_ms
            has_think, has_action = _check_xml_tags(selection.parsed.raw_text, self.spec.prompt_style)
            return {
                "latent_state": selection.parsed.latent_state,
                "think_aloud": selection.parsed.think_aloud,
                "next_action": selection.parsed.next_action,
                "mental_model": selection.parsed.mental_model,
                "raw_text": selection.parsed.raw_text,
                "has_valid_think_tag": has_think,
                "has_valid_next_action_tag": has_action,
                "candidates_evaluated": selection.candidates_evaluated,
                "selected_score": selection.selected_score,
                "satisficed_early": selection.satisficed_early,
                "latency_ms": round(elapsed_ms, 1),
            }
        finally:
            for p in (tmp_fovea, tmp_resize):
                if p and os.path.exists(p):
                    os.unlink(p)

    def raw_generate(
        self,
        prompt_text: str,
        *,
        image_path: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 180,
        seed: int | None = None,
    ) -> str:
        """Generate free-form response (used for pairwise A/B & survey cross-surface audits)."""
        if self.dry_run:
            low = prompt_text.lower()
            if "option 1" in low and "option 2" in low:
                return "CHOICE: OPTION 1\nREASON: Option 1 is way clearer and tells me what I'm paying without confusing tech words."
            if "survey" in low or "scale of 1" in low or "yes or no" in low:
                return "ANSWER: B — I would get confused by the tech words and probably close the tab or ask someone for help."
            return "Hmm, I'm not totally sure what this button does. Let me try going back."

        self.ensure_loaded()
        img_for_model, tmp_path = self.runtime._prepare_image(image_path)
        import os

        try:
            t0 = time.perf_counter()
            self.total_generations += 1
            text = self.runtime.generate_text(
                prompt_text=prompt_text,
                image_path=img_for_model,
                temperature=temperature,
                max_tokens=max_tokens,
                use_logit_bias=self.spec.use_sit_align,
                seed=seed,
            )
            self.total_gen_ms += (time.perf_counter() - t0) * 1000.0
            return text
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def score_completion_nll(
        self,
        prefix_messages: list[dict[str, str]],
        target_text: str,
        *,
        apply_logit_bias: bool | None = None,
        max_seq_len: int = 768,
    ) -> dict[str, float]:
        """
        Compute exact token-level cross-entropy NLL and Perplexity masked strictly
        onto `target_text` tokens using MLX forward logits (zero KV cache).
        """
        if self.dry_run:
            # Deterministic synthetic dry-run values to validate pipeline plumbing
            base = 2.45 if "customervlm" in self.spec.arm_id else 3.10
            n_tok = max(4, len(target_text.split()))
            return {
                "nll_sum": round(base * n_tok, 4),
                "nll_mean": base,
                "n_tokens": float(n_tok),
                "ppl": round(math.exp(base), 3),
            }

        self.ensure_loaded()
        import mlx.core as mx
        import mlx.nn as nn

        tokenizer = getattr(self.runtime.processor, "tokenizer", self.runtime.processor)
        use_bias = self.spec.use_sit_align if apply_logit_bias is None else apply_logit_bias

        try:
            prefix_str = tokenizer.apply_chat_template(
                prefix_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prefix_str = "\n".join(f"{m['role']}: {m['content']}" for m in prefix_messages) + "\nassistant: "

        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        if not target_ids:
            return {"nll_sum": 0.0, "nll_mean": 0.0, "n_tokens": 0.0, "ppl": 1.0}

        # Always keep target tokens intact; left-truncate prefix if needed
        if len(target_ids) > max_seq_len - 16:
            target_ids = target_ids[: max_seq_len - 16]
        max_prefix = max(1, max_seq_len - len(target_ids))
        if len(prefix_ids) > max_prefix:
            prefix_ids = prefix_ids[-max_prefix:]

        all_ids = prefix_ids + target_ids
        p_len = len(prefix_ids)
        tot_len = len(all_ids)

        inp = mx.array([all_ids], dtype=mx.int32)
        lm = getattr(self.runtime.model, "language_model", self.runtime.model)
        try:
            out = lm(inp, cache=None)
        except TypeError:
            out = lm(inp)
        logits = out.logits[0] if hasattr(out, "logits") else out[0]

        pred_logits = logits[p_len - 1 : tot_len - 1].astype(mx.float32)
        if use_bias and self.runtime.logit_bias:
            vocab_sz = int(pred_logits.shape[-1])
            valid_items = [(tid, pen) for tid, pen in self.runtime.logit_bias.items() if 0 <= tid < vocab_sz]
            if valid_items:
                tok_ids = mx.array([t for t, _ in valid_items], dtype=mx.int32)
                penalties = mx.array([p for _, p in valid_items], dtype=mx.float32)
                pred_logits = pred_logits.at[:, tok_ids].add(penalties)

        targets = mx.array(all_ids[p_len:tot_len], dtype=mx.int32)
        losses = nn.losses.cross_entropy(pred_logits, targets, reduction="none")
        mx.eval(losses)

        nll_sum = float(mx.sum(losses).item())
        n_tok = len(target_ids)
        nll_mean = nll_sum / max(1, n_tok)
        ppl = math.exp(min(20.0, nll_mean))
        return {
            "nll_sum": round(nll_sum, 4),
            "nll_mean": round(nll_mean, 4),
            "n_tokens": float(n_tok),
            "ppl": round(ppl, 3),
        }

    def score_option_distribution(
        self,
        prefix_messages: list[dict[str, str]],
        options: list[str],
        *,
        apply_logit_bias: bool = False,
        max_seq_len: int = 768,
    ) -> dict[str, float]:
        """Compute exact next-token probability distribution over discrete option labels (e.g. A..E)."""
        if self.dry_run or not options:
            u = 1.0 / max(1, len(options))
            return {o: round(u, 4) for o in options}

        self.ensure_loaded()
        import mlx.core as mx
        import mlx.nn as nn

        tokenizer = getattr(self.runtime.processor, "tokenizer", self.runtime.processor)
        try:
            prefix_str = tokenizer.apply_chat_template(
                prefix_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prefix_str = "\n".join(f"{m['role']}: {m['content']}" for m in prefix_messages) + "\nassistant: "

        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        if len(prefix_ids) > max_seq_len:
            prefix_ids = prefix_ids[-max_seq_len:]

        inp = mx.array([prefix_ids], dtype=mx.int32)
        lm = getattr(self.runtime.model, "language_model", self.runtime.model)
        try:
            out = lm(inp, cache=None)
        except TypeError:
            out = lm(inp)
        logits = out.logits[0] if hasattr(out, "logits") else out[0]
        last_logits = logits[-1].astype(mx.float32)
        if apply_logit_bias and self.runtime.logit_bias:
            vocab_sz = int(last_logits.shape[-1])
            valid_items = [(tid, pen) for tid, pen in self.runtime.logit_bias.items() if 0 <= tid < vocab_sz]
            if valid_items:
                tok_ids = mx.array([t for t, _ in valid_items], dtype=mx.int32)
                penalties = mx.array([p for _, p in valid_items], dtype=mx.float32)
                last_logits = last_logits.at[tok_ids].add(penalties)

        log_probs = nn.log_softmax(last_logits, axis=-1)
        mx.eval(log_probs)
        vocab_sz = int(log_probs.shape[-1])

        opt_logp: list[float] = []
        for opt in options:
            cand_ids: set[int] = set()
            for variant in (opt, f" {opt}", f"({opt}"):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if len(ids) == 1 and 0 <= ids[0] < vocab_sz:
                    cand_ids.add(ids[0])
            if not cand_ids:
                ids = tokenizer.encode(opt, add_special_tokens=False)
                if ids and 0 <= ids[0] < vocab_sz:
                    cand_ids.add(ids[0])
            if cand_ids:
                vals = [float(log_probs[tid].item()) for tid in sorted(cand_ids)]
                m = max(vals)
                opt_logp.append(m + math.log(sum(math.exp(v - m) for v in vals)))
            else:
                opt_logp.append(-100.0)

        m_all = max(opt_logp)
        exps = [math.exp(v - m_all) for v in opt_logp]
        denom = sum(exps) or 1.0
        return {o: round(e / denom, 6) for o, e in zip(options, exps)}

    def _dry_run_actor_step(self, req: ActorStepRequest) -> dict[str, Any]:
        """Realistic mock outputs strictly for fast --dry-run pipeline verification."""
        img_name = Path(req.screenshot_path).name if req.screenshot_path else ""
        if "jargon" in img_name or "defect" in img_name or "checkout" in img_name or "search_empty" in img_name:
            latent = "confused and impatient, wondering if I clicked the wrong thing"
            if "mobile_clipped" in img_name:
                think = "Wait, that black bar at the bottom is covering the green confirm button on my phone! I can't tap it."
                action = "Try scrolling up or give up and close the page"
            elif "silent_save" in img_name:
                think = "Did I miss a box? I clicked Save twice and nothing moved at all."
                action = "Click Save Changes one more time, then give up if nothing happens"
            elif "unlabelled_icons" in img_name:
                think = "What do those weird triangle and diamond buttons even mean? I don't want to delete someone by mistake."
                action = "Hesitate and back out instead of clicking random shapes"
            elif "disabled" in img_name:
                think = "Why is the submit refund button greyed out? I filled in all three boxes, did I mess something up?"
                action = "Check the fields again and give up if the button stays grey"
            elif "buried_margin" in img_name:
                think = "There are 35 invoices mixed together here. I don't see a way to show only unpaid ones, guess I'll scroll or search."
                action = "Scroll down the invoice list or try searching for unpaid"
            elif "dead_end" in img_name:
                think = "Error 0x80040154? I have no idea what that means and there isn't even a Back button."
                action = "Hit browser Back button and abandon upload"
            elif "cancel" in img_name:
                think = "Wait I have to email them 30 days ahead AND do a phone call just to cancel? Forget this."
                action = "Close the tab and look for how to stop my card charges"
            else:
                think = "What is a workspace slug or RBAC manifest? This looks way too technical for me, maybe I'm on the wrong site."
                action = "Hit Back button and leave the page"
        else:
            latent = "relaxed, screen looks clear and straightforward"
            think = "Oh nice, this is super easy to read. Everything is right there."
            action = "Click the main button to finish"

        raw = f"<latent_state>{latent}</latent_state>\n<think_aloud>{think}</think_aloud>\n<next_action>{action}</next_action>"
        return {
            "latent_state": latent,
            "think_aloud": think,
            "next_action": action,
            "mental_model": None,
            "raw_text": raw,
            "has_valid_think_tag": True,
            "has_valid_next_action_tag": True,
            "candidates_evaluated": 1,
            "selected_score": 0.92,
            "satisficed_early": True,
            "latency_ms": 1.0,
        }
