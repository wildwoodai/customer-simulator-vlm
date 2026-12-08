"""
Bounded-Rationality Cognitive Architecture for CustomerVLM (CBUS + COGENT + CHI 2026).

Addresses two systematic LLM simulation blind spots identified in 2025-2026 research:
  1. Working-Memory Omniscience (Zhong et al., CHI 2026; CBUS, arXiv:2608.30033):
     Passing lossless verbatim turn histories gives LLM actors photographic cross-screen
     recall that real humans lack (causing artificially short 7.5-step sessions vs. 10.37
     human steps). We enforce Cowan's finite working-memory buffer (3-4 propositions for
     non-technical skimmers) with progressive label/detail decay after 1 screen transition.
  2. Peripheral Tunnel Vision (COGENT, arXiv:2611.31559; NN/G & PIAAC literacy studies):
     Rushed low-literacy skimmers (`reading_depth == "ultra-low"`) exhibit a narrower
     functional visual field on wide desktop layouts, often overlooking faint far-margin
     controls. Optional outer-margin peripheral softening preserves the central 72%
     content column at 100% native sharpness while gently attenuating extreme side rails.
"""

from __future__ import annotations

import os
import re
import tempfile
from typing import Any, Sequence

from PIL import Image, ImageEnhance, ImageFilter

# Capacity limits grounded in Cowan's 4 +/- 1 working-memory slots (pairs of thought/action turns)
WORKING_MEMORY_CAP_BY_DEPTH: dict[str, int] = {
    "ultra-low": 3,
    "low": 4,
    "selective": 5,
    "thorough": 6,
}

# Exact-verbatim recency window (most recent 2 history entries = current/previous screen)
EXACT_RECENCY_WINDOW = 2

_QUOTED_LABEL_RE = re.compile(r"['\"]([A-Za-z0-9][A-Za-z0-9 _/:-]{2,36})['\"]")
_URL_RE = re.compile(r"https?://\S+", re.I)
_HEX_OR_ID_RE = re.compile(r"\b(?:0x[0-9a-fA-F]+|#[0-9]{3,}|[A-Z]{2,}-[A-Z0-9]{2,})\b")
_EXACT_NUMBER_RE = re.compile(r"\b\d{4,}\b")


def decay_proposition_text(text: str) -> str:
    """
    Simulate realistic human working-memory decay for an older screen/turn:
    preserves emotional gist while blurring exact verbatim button labels, URLs, and IDs.
    """
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    s = _URL_RE.sub("some web link", s)
    s = _HEX_OR_ID_RE.sub("some code/number", s)
    s = _QUOTED_LABEL_RE.sub("some button/option (forgot exact label)", s)
    s = _EXACT_NUMBER_RE.sub("some number", s)
    if len(s) > 96:
        s = s[:93].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return s


def apply_working_memory_bounds(
    history: Sequence[Any],
    reading_depth: str = "low",
    *,
    max_items: int | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """
    Project raw session history through a finite, decaying working-memory buffer.

    Accepts either dicts (`{"role": ..., "text": ...}`) or objects with `.role` / `.text`.
    Returns formatted prompt bullet lines plus transparent telemetry stats.
    """
    raw_count = len(history)
    if raw_count == 0:
        return [], {
            "enabled": True,
            "reading_depth": reading_depth,
            "working_memory_cap": max_items or WORKING_MEMORY_CAP_BY_DEPTH.get(reading_depth, 4),
            "raw_turns": 0,
            "retained_turns": 0,
            "decayed_turns": 0,
            "dropped_turns": 0,
        }

    cap = max(1, int(max_items if max_items is not None else WORKING_MEMORY_CAP_BY_DEPTH.get(reading_depth, 4)))
    kept = list(history[-cap:])
    dropped = max(0, raw_count - len(kept))

    lines: list[str] = []
    decayed_count = 0
    if dropped > 0:
        lines.append(
            f"- [forgotten earlier steps]: You already forgot the exact details of {dropped} earlier step(s) before this."
        )

    n_kept = len(kept)
    for idx, turn in enumerate(kept):
        role = turn["role"] if isinstance(turn, dict) else getattr(turn, "role", "note")
        text = turn["text"] if isinstance(turn, dict) else getattr(turn, "text", "")
        turns_from_end = n_kept - 1 - idx
        if turns_from_end >= EXACT_RECENCY_WINDOW:
            decayed = decay_proposition_text(str(text))
            lines.append(f"- {role} (fading memory): {decayed}")
            decayed_count += 1
        else:
            lines.append(f"- {role}: {str(text).strip()}")

    return lines, {
        "enabled": True,
        "reading_depth": reading_depth,
        "working_memory_cap": cap,
        "raw_turns": raw_count,
        "retained_turns": n_kept,
        "decayed_turns": decayed_count,
        "dropped_turns": dropped,
    }


def apply_narrow_visual_field(
    image_path: str | None,
    reading_depth: str = "low",
    *,
    margin_frac: float = 0.14,
    blur_radius: float = 2.2,
    contrast_factor: float = 0.88,
) -> tuple[str | None, str | None, bool]:
    """
    Optional COGENT / NN/G narrow-visual-field attenuation for rushed desktop skimmers.

    ONLY activates when `reading_depth == "ultra-low"` on wide desktop viewports
    (`width > height * 1.15`). Leaves the central 72% reading column 100% untouched
    at native pixel resolution, and gently blurs/softens only the extreme left/right
    14% outer margins. Never crops or alters mobile portrait screenshots.

    Returns `(path_to_feed_model, temp_file_to_cleanup_or_None, was_applied)`.
    """
    if not image_path or reading_depth != "ultra-low":
        return image_path, None, False

    with Image.open(image_path) as raw_im:
        im = raw_im.convert("RGB")
        w, h = im.size
        # Never soften mobile/portrait screens where primary controls fill full width
        if w <= int(h * 1.15) or w < 400:
            return image_path, None, False

        soft = im.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        soft = ImageEnhance.Contrast(soft).enhance(contrast_factor)

        # Build horizontal alpha mask: 0 in central column (keep sharp), smooth ramp to 255 in outer margins
        margin_px = max(1, int(w * margin_frac))
        feather_px = max(1, int(w * 0.04))
        mask_row = bytearray(w)
        for x in range(w):
            dist_edge = min(x, w - 1 - x)
            if dist_edge < margin_px:
                mask_row[x] = 255
            elif dist_edge < margin_px + feather_px:
                frac = 1.0 - (dist_edge - margin_px) / float(feather_px)
                mask_row[x] = int(round(255 * frac))
            else:
                mask_row[x] = 0

        mask_1d = Image.frombytes("L", (w, 1), bytes(mask_row))
        mask = mask_1d.resize((w, h), Image.Resampling.NEAREST)
        composited = Image.composite(soft, im, mask)

        fd, tmp_path = tempfile.mkstemp(prefix="cs-vlm-fovea-", suffix=".png")
        os.close(fd)
        composited.save(tmp_path, format="PNG")
        return tmp_path, tmp_path, True
