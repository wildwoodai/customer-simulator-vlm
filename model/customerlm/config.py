from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = MODEL_ROOT / "artifacts"

# Default unified multimodal backbone (Apache 2.0, ~5 GB unified RAM in 4-bit MLX on M6 32 GB)
DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
FAST_MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


@dataclass(frozen=True)
class ServerConfig:
    model_id: str
    adapter_path: str | None
    host: str
    port: int
    max_image_side: int
    max_tokens: int
    sit_align_candidates: int
    dry_run: bool
    kids_adapter_path: str | None = None


def detect_kids_adapter() -> str | None:
    env_kids = os.environ.get("CUSTOMERLM_KIDS_ADAPTER_PATH", "").strip()
    if env_kids:
        return env_kids
    kids_lora = ARTIFACTS_DIR / "adapters" / "customervlm-kids-lora"
    if kids_lora.exists() and any(kids_lora.glob("*.safetensors")):
        return str(kids_lora)
    return None


def detect_default_model_and_adapter() -> tuple[str, str | None]:
    env_model = os.environ.get("CUSTOMERLM_MODEL_ID", "").strip()
    env_adapter = os.environ.get("CUSTOMERLM_ADAPTER_PATH", "").strip() or None

    # 1. Prefer lossless CustomerVLM-v3/v4 Exact QR-SVD Rank-32 LoRA adapter on base Qwen2.5-VL-7B-Instruct-4bit
    #    (avoids the +0.614 PPL double-4-bit re-quantization penalty of fused exports!)
    model_id = env_model or DEFAULT_MODEL_ID
    if env_adapter:
        return model_id, env_adapter
    v3_lora = ARTIFACTS_DIR / "adapters" / "customervlm-v3-lora"
    if not env_model and v3_lora.exists() and any(v3_lora.glob("*.safetensors")):
        return DEFAULT_MODEL_ID, str(v3_lora)

    # 2. Fallback to locally fused CustomerVLM-v2 (multimodal), then v1 export if present
    for candidate_name in ("customervlm-v2-mlx", "customervlm-7b-mlx"):
        fused_dir = ARTIFACTS_DIR / candidate_name
        if not env_model and fused_dir.exists() and any(fused_dir.glob("*.safetensors")):
            return str(fused_dir), None

    # 3. Fallback to latest local DPO or SFT LoRA adapter if present
    for candidate in (ARTIFACTS_DIR / "adapters" / "dpo", ARTIFACTS_DIR / "adapters" / "sft"):
        if candidate.exists() and any(candidate.glob("*.safetensors")):
            return model_id, str(candidate)
    return model_id, None


def load_config(
    host: str = "127.0.0.1",
    port: int = 8787,
    dry_run: bool = False,
) -> ServerConfig:
    model_id, adapter_path = detect_default_model_and_adapter()
    return ServerConfig(
        model_id=model_id,
        adapter_path=adapter_path,
        kids_adapter_path=detect_kids_adapter(),
        host=os.environ.get("CUSTOMERLM_HOST", host),
        port=int(os.environ.get("CUSTOMERLM_PORT", str(port))),
        max_image_side=int(os.environ.get("CUSTOMERLM_MAX_IMAGE_SIDE", "1024")),
        max_tokens=int(os.environ.get("CUSTOMERLM_MAX_TOKENS", "260")),
        sit_align_candidates=int(os.environ.get("CUSTOMERLM_SIT_CANDIDATES", "3")),
        dry_run=dry_run or os.environ.get("CUSTOMERLM_DRY_RUN", "0") == "1",
    )
