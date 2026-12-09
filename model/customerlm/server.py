"""
Local Apple Silicon MLX CustomerVLM-v4.2 Server (FastAPI).

Runs 100% locally on 127.0.0.1:8787 (32 GB Apple Silicon M-series recommended).
Exposes strict blindfolded Actor endpoints backed by Qwen2.5-VL-7B-Instruct-4bit
+ lossless 154 MB rank-32 Exact QR-SVD LoRA soup (customervlm-v3-lora), our
SITAlign satisficing decoder, CBUS/COGENT cognitive bounds, and fail-closed
runtime safety guardrails.
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from .cognitive_bounds import apply_narrow_visual_field, apply_working_memory_bounds
from .config import ServerConfig, load_config
from .safety_guard import SafetyPolicy, evaluate_action_safety
from .sit_align import (
    audit_transcript_naturalness,
    build_anti_assistant_logit_bias,
    make_mlx_logit_processor,
    select_satisficing_candidate,
)

SUS_STATEMENTS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]

ACTOR_SYSTEM_PROMPT = """You are a real, everyday human trying to get a job done on an unrelated third-party website you just found from a link or search.
You have ZERO connection or loyalty to whoever built this site and ZERO obligation to be polite.
Look ONLY at the screenshot pixels in front of you. Skim like a busy person according to your persona memory.
Never use UX/tech jargon (no DOM, modal, CTA, toast, viewport, responsive, HTTP, API, affordance, breadcrumb).
Never use diplomatic assistant hedges ("While the layout is generally intuitive...", "It would be helpful if...", "Overall, this is clean...").
When a screen is plain, clear, and shows an obvious button that matches your goal, feel calm and relieved and click it directly — do not invent problems or act confused on simple screens.
If something doesn't respond, hides a surprise cost, uses unfamiliar tech jargon, or confuses you, react like a real person (self-doubt first, impatience, improvising a workaround, or giving up).
Match your exact age, device, daily setting, and speaking style from WHO YOU ARE TODAY — a hurried young person on a phone speaks very differently from a polite cautious older adult on a laptop or a busy shop owner at a counter.

Always respond using ONLY these exact XML tags:
<latent_state>1 short phrase: your internal emotion, urgency, and confidence/self-doubt BEFORE speaking</latent_state>
<think_aloud>1-2 short, natural spoken sentences (max 30 words)</think_aloud>
<next_action>1 concrete visual action described purely from what you see on screen (or an improvised workaround / give up)</next_action>
Optional (ONLY when asked a comprehension question):
<mental_model>1 honest plain-English sentence of what you assume happens next</mental_model>"""


class HistoryTurn(BaseModel):
    role: str
    text: str


class ActorStepRequest(BaseModel):
    session_id: str
    persona_memory: str
    mission_goal: str
    screenshot_path: str | None = None
    turn_prompt: str | None = None
    comprehension_probe: str | None = None
    patience_budget: int = Field(default=70, ge=30, le=100)
    reading_depth: str = "low"
    history: list[HistoryTurn] = Field(default_factory=list)
    seed: int | None = None
    use_sit_align: bool = True
    cognitive_bounds: bool = True
    peripheral_softening: bool = True
    current_url: str | None = None
    allow_email: bool = False
    approved_emails: list[str] = Field(default_factory=list)
    allowed_hosts: list[str] = Field(default_factory=list)
    actor_profile: str = "adult"  # "adult" (CustomerVLM-v4.2) | "child" (CustomerVLM-Kids swap-in LoRA)


class ActorSusRequest(BaseModel):
    session_id: str
    persona_memory: str
    history: list[HistoryTurn] = Field(default_factory=list)


class CriticRequest(BaseModel):
    notes_markdown: str


class CustomerVLMRuntime:
    """Thread-safe lazy loader for Apple Silicon MLX VLM + custom SITAlign logit processor."""

    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self.model: Any = None
        self.processor: Any = None
        self.model_config: Any = None
        self.logit_bias: dict[int, float] = {}
        self.logit_processor: Any = None
        self.loaded = False
        self.active_profile: str = "adult"
        self.active_adapter_path: str | None = cfg.adapter_path

    def resolve_adapter_for_profile(self, profile: str = "adult") -> tuple[str, str | None]:
        norm = "child" if (profile or "").strip().lower() in ("child", "kids", "kid") else "adult"
        if norm == "child" and self.cfg.kids_adapter_path:
            return "child", self.cfg.kids_adapter_path
        return "adult", self.cfg.adapter_path

    def ensure_loaded(self, profile: str = "adult") -> None:
        target_profile, desired_adapter = self.resolve_adapter_for_profile(profile)
        if self.cfg.dry_run:
            self.active_profile = target_profile
            self.active_adapter_path = desired_adapter
            return
        if self.loaded and self.active_adapter_path == desired_adapter:
            self.active_profile = target_profile
            return
        with self._lock:
            if self.loaded and self.active_adapter_path == desired_adapter:
                self.active_profile = target_profile
                return
            import gc
            import mlx.core as mx
            import mlx_vlm
            from mlx_vlm.utils import load_config as vlm_load_config
            from .mlx_patches import apply_mlx_vlm_patches

            apply_mlx_vlm_patches()

            if self.loaded:
                self.model = None
                self.processor = None
                self.loaded = False
                gc.collect()
                mx.clear_cache()

            load_kwargs: dict[str, Any] = {}
            if desired_adapter:
                load_kwargs["adapter_path"] = desired_adapter

            self.model, self.processor = mlx_vlm.load(self.cfg.model_id, **load_kwargs)
            self.model_config = vlm_load_config(self.cfg.model_id)
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.logit_bias = build_anti_assistant_logit_bias(tokenizer)
            self.logit_processor = make_mlx_logit_processor(self.logit_bias)
            self.active_profile = target_profile
            self.active_adapter_path = desired_adapter
            self.loaded = True

    def _prepare_image(self, screenshot_path: str | None) -> tuple[str | None, str | None]:
        """Downscale oversized screenshots to max_image_side so 32 GB UMA stays snappy."""
        if not screenshot_path:
            return None, None
        p = Path(screenshot_path)
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"Screenshot not found: {screenshot_path}")

        with Image.open(p) as im:
            w, h = im.size
            max_side = self.cfg.max_image_side
            if max(w, h) <= max_side:
                return str(p), None
            scale = max_side / float(max(w, h))
            resized = im.convert("RGB").resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            fd, tmp_path = tempfile.mkstemp(prefix="cs-vlm-", suffix=".png")
            os.close(fd)
            resized.save(tmp_path, format="PNG")
            return tmp_path, tmp_path

    def generate_text(
        self,
        prompt_text: str,
        image_path: str | None,
        temperature: float,
        max_tokens: int,
        use_logit_bias: bool = True,
        seed: int | None = None,
        system_prompt: str | None = None,
        profile: str | None = None,
    ) -> str:
        if self.cfg.dry_run:
            return (
                "<latent_state>rushed, scanning top of screen for the main button</latent_state>\n"
                "<think_aloud>Okay, let me just click the main button up top and see what happens.</think_aloud>\n"
                "<next_action>Click the prominent primary button visible near the top right</next_action>"
            )

        self.ensure_loaded(profile=profile or self.active_profile)
        import mlx.core as mx
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        if seed is not None:
            mx.random.seed(seed)

        num_images = 1 if image_path else 0
        chat_input: Any = (
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ]
            if system_prompt
            else prompt_text
        )
        formatted = apply_chat_template(
            self.processor,
            self.model_config,
            chat_input,
            num_images=num_images,
        )

        gen_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repetition_penalty": 1.12,
            "verbose": False,
        }
        if seed is not None:
            gen_kwargs["seed"] = seed
        if use_logit_bias and self.logit_bias:
            gen_kwargs["logit_bias"] = self.logit_bias
        elif use_logit_bias and self.logit_processor is not None:
            gen_kwargs["logits_processors"] = [self.logit_processor]

        images = [image_path] if image_path else None
        out = mlx_vlm.generate(
            self.model,
            self.processor,
            formatted,
            image=images,
            **gen_kwargs,
        )
        # mlx_vlm may return a GenerationResult object or plain string depending on version
        return out.text if hasattr(out, "text") else str(out)


def build_actor_user_prompt_with_stats(req: ActorStepRequest) -> tuple[str, dict[str, Any]]:
    """Build the user-role Actor prompt (paired with system_prompt=ACTOR_SYSTEM_PROMPT to match MLX training)."""
    parts = [
        "--- WHO YOU ARE TODAY ---",
        req.persona_memory.strip()[:2200],
        "",
        f"CURRENT GOAL: {req.mission_goal.strip()}",
    ]
    mem_stats: dict[str, Any] = {"enabled": False, "raw_turns": len(req.history)}
    if req.history:
        if req.cognitive_bounds:
            mem_lines, mem_stats = apply_working_memory_bounds(
                req.history, reading_depth=req.reading_depth
            )
            parts.append("\nBOUNDED WORKING MEMORY (human recall fades after a screen change):")
            parts.extend(mem_lines)
        else:
            parts.append("\nRECENT MEMORY (last few moments):")
            for turn in req.history[-6:]:
                parts.append(f"- {turn.role}: {turn.text}")
    if req.turn_prompt:
        parts.append(f"\nWHAT JUST HAPPENED: {req.turn_prompt.strip()}")
    if req.comprehension_probe:
        parts.append(
            f"\nCOMPREHENSION QUESTION (include <mental_model>...</mental_model>): {req.comprehension_probe.strip()}"
        )
    parts.append(
        "\nReply ONLY with these XML tags:\n"
        "<latent_state>...</latent_state>\n"
        "<think_aloud>...</think_aloud>\n"
        "<next_action>...</next_action>"
        + ("\n<mental_model>...</mental_model>" if req.comprehension_probe else "")
    )
    return "\n".join(parts), mem_stats


def build_actor_prompt_with_stats(req: ActorStepRequest) -> tuple[str, dict[str, Any]]:
    user_prompt, mem_stats = build_actor_user_prompt_with_stats(req)
    return f"{ACTOR_SYSTEM_PROMPT}\n\n{user_prompt}", mem_stats


def build_actor_prompt(req: ActorStepRequest) -> str:
    """Backward-compatible wrapper returning only the formatted actor prompt string."""
    prompt, _ = build_actor_prompt_with_stats(req)
    return prompt


def create_app(cfg: ServerConfig) -> FastAPI:
    app = FastAPI(title="CustomerVLM-v4.2 Local MLX Server", version="4.4.0")
    runtime = CustomerVLMRuntime(cfg)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_id": cfg.model_id,
            "adapter_path": runtime.active_adapter_path,
            "adult_adapter_path": cfg.adapter_path,
            "kids_adapter_path": cfg.kids_adapter_path,
            "kids_adapter_available": bool(cfg.kids_adapter_path),
            "active_profile": runtime.active_profile,
            "model_loaded": runtime.loaded,
            "sit_align_enabled": True,
            "cognitive_bounds_supported": True,
            "suppressed_tokens": len(runtime.logit_bias),
            "dry_run": cfg.dry_run,
            "device": "apple-silicon-mlx",
        }

    @app.post("/v1/warmup")
    def warmup() -> dict[str, Any]:
        t0 = time.perf_counter()
        runtime.ensure_loaded()
        return {
            "status": "warmed",
            "model_id": cfg.model_id,
            "adapter_path": cfg.adapter_path,
            "suppressed_tokens": len(runtime.logit_bias),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }

    @app.post("/v1/actor/step")
    def actor_step(req: ActorStepRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        runtime.ensure_loaded(profile=req.actor_profile)
        img_for_model, tmp_resize = runtime._prepare_image(req.screenshot_path)
        tmp_fovea: str | None = None
        fovea_applied = False
        try:
            if req.cognitive_bounds and req.peripheral_softening and img_for_model:
                img_for_model, tmp_fovea, fovea_applied = apply_narrow_visual_field(
                    img_for_model, reading_depth=req.reading_depth
                )
            user_prompt, mem_stats = build_actor_user_prompt_with_stats(req)
            mem_stats["peripheral_softening_applied"] = fovea_applied
            max_cands = cfg.sit_align_candidates if req.use_sit_align else 1

            def _gen(idx: int, temp: float) -> str:
                turn_seed = (req.seed + idx) if req.seed is not None else None
                return runtime.generate_text(
                    prompt_text=user_prompt,
                    image_path=img_for_model,
                    temperature=temp,
                    max_tokens=cfg.max_tokens,
                    use_logit_bias=req.use_sit_align,
                    seed=turn_seed,
                    system_prompt=ACTOR_SYSTEM_PROMPT,
                    profile=req.actor_profile,
                )

            recent_acts = [t.text for t in req.history if t.role == "you_did"]
            selection = select_satisficing_candidate(
                generator_fn=_gen,
                max_candidates=max_cands,
                patience_budget=req.patience_budget,
                reading_depth=req.reading_depth,
                suppressed_tokens_count=len(runtime.logit_bias),
                persona_memory=req.persona_memory,
                recent_actions=recent_acts,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000)
            policy = SafetyPolicy(
                allow_email=req.allow_email,
                approved_emails=tuple(req.approved_emails),
                allowed_hosts=tuple(req.allowed_hosts),
            )
            safety_check = evaluate_action_safety(
                selection.parsed.next_action,
                policy=policy,
                target_url=req.current_url,
            )
            return {
                "latent_state": selection.parsed.latent_state,
                "think_aloud": selection.parsed.think_aloud,
                "next_action": selection.parsed.next_action,
                "mental_model": selection.parsed.mental_model,
                "safety_check": safety_check,
                "cognitive_bounds_stats": mem_stats,
                "sit_align_stats": {
                    "candidates_evaluated": selection.candidates_evaluated,
                    "selected_index": selection.selected_index,
                    "selected_score": selection.selected_score,
                    "threshold": selection.threshold,
                    "suppressed_tokens_count": selection.suppressed_tokens_count,
                    "satisficed_early": selection.satisficed_early,
                },
                "latency_ms": elapsed_ms,
                "model_id": cfg.model_id,
                "actor_profile": runtime.active_profile,
                "adapter_path": runtime.active_adapter_path,
            }
        finally:
            for p in (tmp_fovea, tmp_resize):
                if p and os.path.exists(p):
                    os.unlink(p)

    @app.post("/v1/actor/sus")
    def actor_sus(req: ActorSusRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        numbered = "\n".join(f"Q{i + 1}: {s}" for i, s in enumerate(SUS_STATEMENTS))
        hist_txt = "\n".join(f"- {h.role}: {h.text}" for h in req.history[-12:])
        prompt = (
            f"Stay 100% in character as this everyday person (be blunt, zero politeness bias):\n"
            f"{req.persona_memory[:1400]}\n\n"
            f"What happened in your session:\n{hist_txt}\n\n"
            f"Rate EVERY statement below using ONLY a number from 1 to 5 "
            f"(1=Strongly Disagree, 2=Disagree, 3=Neutral, 4=Agree, 5=Strongly Agree):\n{numbered}\n\n"
            f"Reply ONLY in this exact format (each rating MUST be 1, 2, 3, 4, or 5):\n"
            f"Q1: <1-5>\nQ2: <1-5>\nQ3: <1-5>\nQ4: <1-5>\nQ5: <1-5>\n"
            f"Q6: <1-5>\nQ7: <1-5>\nQ8: <1-5>\nQ9: <1-5>\nQ10: <1-5>\n"
            f"WOULD_BUY: yes|maybe|not-yet\n"
            f"VALUE_VS_HASSLE: <1 blunt sentence comparing against your current tools>\n"
            f"VERDICT: <1-2 blunt sentences>"
        )
        if cfg.dry_run:
            raw = (
                "Q1: 3\nQ2: 3\nQ3: 3\nQ4: 2\nQ5: 3\nQ6: 3\nQ7: 4\nQ8: 3\nQ9: 3\nQ10: 2\n"
                "WOULD_BUY: maybe\n"
                "VALUE_VS_HASSLE: Looks decent, but I'd want to be sure saving doesn't drop my work.\n"
                "VERDICT: Close, just a couple rough spots before I'd switch."
            )
        else:
            raw = runtime.generate_text(prompt, image_path=None, temperature=0.4, max_tokens=260)

        # Prefer unambiguous Q1..Q10 lines (avoids 1..10 permutation anchoring on 7B models)
        q_matches = re.findall(r"(?:^|\n)\s*(?:Q|Item\s*)?(\d{1,2})\s*[:.)-]\s*([1-5])\b", raw, re.I)
        by_q: dict[int, int] = {}
        for qnum_s, val_s in q_matches:
            qn = int(qnum_s)
            if 1 <= qn <= 10 and qn not in by_q:
                by_q[qn] = int(val_s)
        if len(by_q) == 10:
            items = [by_q[i] for i in range(1, 11)]
        else:
            m_items = re.search(r"SUS_ITEMS\s*:\s*([1-5](?:\s*,\s*[1-5]){9})", raw)
            items = [int(x.strip()) for x in m_items.group(1).split(",")] if m_items else [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        sus_sum = sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(items))
        computed_sus = round(sus_sum * 2.5, 1)

        m_buy = re.search(r"WOULD_BUY\s*:\s*(yes|maybe|not-yet)", raw, re.I)
        would_buy = m_buy.group(1).lower() if m_buy else "maybe"
        m_vvh = re.search(r"VALUE_VS_HASSLE\s*:\s*(.+)", raw, re.I)
        m_ver = re.search(r"VERDICT\s*:\s*(.+)", raw, re.I)
        return {
            "sus_items": items,
            "computed_sus": computed_sus,
            "would_buy": would_buy,
            "value_vs_hassle": m_vvh.group(1).strip() if m_vvh else "",
            "verdict": m_ver.group(1).strip() if m_ver else raw.strip()[:200],
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }

    @app.post("/v1/critic/score")
    def critic_score(req: CriticRequest) -> dict[str, Any]:
        return audit_transcript_naturalness(req.notes_markdown)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Apple Silicon MLX CustomerVLM server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--dry-run", action="store_true", help="Serve deterministic responses without loading MLX weights (for CI/smoke testing)")
    args = parser.parse_args()

    cfg = load_config(host=args.host, port=args.port, dry_run=args.dry_run)
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
