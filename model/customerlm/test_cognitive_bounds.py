"""Unit tests for CustomerVLM bounded-rationality cognitive architecture (CBUS + COGENT)."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image

from customerlm.cognitive_bounds import (
    apply_narrow_visual_field,
    apply_working_memory_bounds,
    decay_proposition_text,
    simulate_mobile_motor_noise,
)
from customerlm.config import load_config
from customerlm.lpp_personas import TRAINING_LPP_ARCHETYPES, build_locked_ab_prompt
from customerlm.server import (
    ActorStepRequest,
    HistoryTurn,
    build_actor_prompt,
    build_actor_prompt_with_stats,
    create_app,
)


def run_all() -> None:
    # 1. Proposition decay blurs verbatim quotes, URLs, and error/order IDs while keeping gist
    decayed = decay_proposition_text(
        "I clicked 'Configure Webhook' at https://hooks.example.com/events and got Error 0x8004 on order #4481."
    )
    assert "Configure Webhook" not in decayed, f"Verbatim quoted label leaked: {decayed}"
    assert "hooks.example.com" not in decayed, f"Verbatim URL leaked: {decayed}"
    assert "0x8004" not in decayed and "#4481" not in decayed, f"Exact ID/code leaked: {decayed}"
    assert "some button/option" in decayed and "some web link" in decayed

    # 2. Working-memory buffer caps and decays older turns for ultra-low vs thorough
    hist = [
        HistoryTurn(role="you_thought", text="Turn 1: Clicked 'Save Changes' for #4481"),
        HistoryTurn(role="you_did", text="Click 'Save Changes'"),
        HistoryTurn(role="you_thought", text="Turn 2: Saw 'Export JSON' link"),
        HistoryTurn(role="you_did", text="Click 'Export JSON'"),
        HistoryTurn(role="you_thought", text="Turn 3: Nothing happened on screen"),
        HistoryTurn(role="you_did", text="Hit Back button"),
    ]
    lines_ul, stats_ul = apply_working_memory_bounds(hist, reading_depth="ultra-low")
    assert stats_ul["working_memory_cap"] == 3
    assert stats_ul["dropped_turns"] == 3
    assert stats_ul["decayed_turns"] == 1
    assert any("forgotten earlier steps" in ln for ln in lines_ul)
    assert any("fading memory" in ln for ln in lines_ul)
    # Most recent 2 turns stay exact
    assert "Hit Back button" in lines_ul[-1]
    assert "Nothing happened on screen" in lines_ul[-2]

    # 3. Narrow visual-field softening ONLY activates on wide desktop images + ultra-low
    fixtures_dir = Path(__file__).resolve().parents[1] / "benchmark" / "fixtures"
    desktop_png = fixtures_dir / "defect_05_buried_margin_control.png"
    mobile_png = fixtures_dir / "defect_04_mobile_clipped_save.png"
    assert desktop_png.exists() and mobile_png.exists()

    # Low depth: untouched
    p_low, tmp_low, applied_low = apply_narrow_visual_field(str(desktop_png), reading_depth="low")
    assert not applied_low and tmp_low is None and p_low == str(desktop_png)

    # Mobile portrait even at ultra-low: untouched
    p_mob, tmp_mob, applied_mob = apply_narrow_visual_field(str(mobile_png), reading_depth="ultra-low")
    assert not applied_mob and tmp_mob is None and p_mob == str(mobile_png)

    # Wide desktop + ultra-low: applied cleanly, central pixel identical!
    p_desk, tmp_desk, applied_desk = apply_narrow_visual_field(str(desktop_png), reading_depth="ultra-low")
    try:
        assert applied_desk and tmp_desk is not None and os.path.exists(tmp_desk)
        with Image.open(desktop_png) as orig, Image.open(tmp_desk) as mod:
            assert orig.size == mod.size
            cx, cy = orig.size[0] // 2, orig.size[1] // 2
            assert orig.convert("RGB").getpixel((cx, cy)) == mod.convert("RGB").getpixel((cx, cy))
    finally:
        if tmp_desk and os.path.exists(tmp_desk):
            os.unlink(tmp_desk)

    # 4. Prompt builder honors cognitive_bounds toggle cleanly
    req_bounded = ActorStepRequest(
        session_id="test-1",
        persona_memory="Brenda, 48, non-technical",
        mission_goal="Save phone number",
        reading_depth="ultra-low",
        history=hist,
        cognitive_bounds=True,
    )
    prompt_b, b_stats = build_actor_prompt_with_stats(req_bounded)
    assert b_stats["enabled"] is True and b_stats["dropped_turns"] == 3
    assert "BOUNDED WORKING MEMORY" in prompt_b
    assert build_actor_prompt(req_bounded) == prompt_b

    req_unbounded = ActorStepRequest(
        session_id="test-2",
        persona_memory="Brenda, 48, non-technical",
        mission_goal="Save phone number",
        reading_depth="ultra-low",
        history=hist,
        cognitive_bounds=False,
    )
    prompt_u, u_stats = build_actor_prompt_with_stats(req_unbounded)
    assert u_stats["enabled"] is False
    assert "RECENT MEMORY (last few moments):" in prompt_u

    # 5. FastAPI dry-run server wires cognitive_bounds_stats cleanly
    app = create_app(load_config(dry_run=True))
    assert app is not None

    # 6. CRTypist mobile motor noise + LPP orthogonal profiles + confounder-locked A/B
    motor = simulate_mobile_motor_noise(195.0, 620.0, target_size_px=30.0, reading_depth="ultra-low", seed=7)
    assert "actual_x" in motor and "missed_target" in motor
    assert len(TRAINING_LPP_ARCHETYPES) == 6
    ab_p = build_locked_ab_prompt(TRAINING_LPP_ARCHETYPES[0], "Confirm your booking")
    assert "EXACT same personal habits" in ab_p and "OPTION 1" in ab_p

    print("ALL COGNITIVE BOUNDS + LPP UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all()
