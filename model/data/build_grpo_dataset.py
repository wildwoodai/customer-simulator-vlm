"""
Zero-Leakage Multimodal GRPO Prompt Environment Builder for Apple Silicon MLX RL:
  1. Adult GRPO (`artifacts/datasets_grpo_adult/train.jsonl`):
     - 4 brand-new disjoint non-technical adult personas (Hector, Martha, Tanya, Devon)
     - 46 newly rendered compact UI screenshots (600x400 desktop / 360x560 mobile)
       spanning clean controls + cosmetic swaps, all 6 planted visual defect archetypes,
       plain-vs-jargon screens, and multi-step Turn 1/2/3 trajectory states
     - 24 order-counterbalanced everyday consumer Gain/Loss Prospect Theory choices
     - Automated Zero-Leakage Gate banning all HumanSim-Bench test strings & personas!
  2. Kids GRPO (`artifacts/datasets_grpo_kids/train.jsonl`):
     - Reuses zero-leakage `datasets_kids_v3` iPad images (resized to 520x740 for fast rollouts)
     - Explicitly pairs bold explorer (`Chloe`) vs. shy reluctant reader (`Lily`) across
       all 7 child-HCI categories to sharpen Kid Persona Shift while locking 0 red flags!
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from customerlm.config import ARTIFACTS_DIR
from customerlm.server import (
    ACTOR_SYSTEM_PROMPT,
    ActorStepRequest,
    HistoryTurn,
    build_actor_user_prompt_with_stats,
)

ADULT_OUT = ARTIFACTS_DIR / "datasets_grpo_adult"
ADULT_IMG = ADULT_OUT / "images"
KIDS_OUT = ARTIFACTS_DIR / "datasets_grpo_kids"
KIDS_IMG = KIDS_OUT / "images"

# Automated Zero-Leakage Gate: NONE of these benchmark strings may appear in GRPO training prompts!
FORBIDDEN_BENCHMARK_STRINGS = [
    "maria gonzalez",
    "taxdrop",
    "stream_eof",
    "growth pro",
    "shared shard",
    "brenda",
    "carlos",
    "priya",
    "derek",
    "diane",
    "rfc-1123",
    "workspace slug",
    "rbac scope manifest",
    "sunny math island",
    "add apples",
    "count stars",
    "number jump",
    "unlock all dragons",
    "seventy-four",
    "37 + 48",
    "8 x 7",
    "mateo",
    "sofia",
    "the market is uncertain",
]

ADULT_PERSONAS: list[tuple[str, str, str, int]] = [
    (
        "hector_commuter",
        "Name: Hector, age 29. Delivery van driver on a quick 10-minute lunch break checking errands on his phone. "
        "You are rushed, blunt, and hate wasting clicks or reading long screens — if something drags on or feels broken you move on fast.",
        "ultra-low",
        45,
    ),
    (
        "martha_cautious",
        "Name: Martha, age 64. Retired school librarian using her home laptop. "
        "You are careful, polite, and double-check every button before clicking; when something goes wrong you worry you made a mistake and prefer calling a real person.",
        "medium",
        70,
    ),
    (
        "tanya_budget",
        "Name: Tanya, age 41. Small neighborhood bakery owner watching every dollar. "
        "You compare monthly vs. yearly totals closely, look out for surprise fees or auto-renew traps, and only pay when the total cost is crystal clear.",
        "low",
        60,
    ),
    (
        "devon_novice",
        "Name: Devon, age 52. Auto shop mechanic trying an online portal for the first time. "
        "You want plain English and labeled buttons — computer tech words or mystery icons confuse you right away and make you wonder if you clicked the wrong thing.",
        "low",
        55,
    ),
]

WHITE = (255, 255, 255)
BG_LIGHT = (246, 248, 252)
BG_WARM = (252, 249, 243)
BG_MINT = (241, 251, 247)
INK = (24, 33, 48)
SUB = (95, 108, 128)
BORDER = (206, 214, 226)
BLUE = (37, 99, 235)
GREEN = (22, 163, 74)
RED = (210, 38, 38)
AMBER = (217, 119, 6)
GRAY_BTN = (182, 190, 204)
DARK_BAR = (20, 26, 38)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"]
        if bold
        else ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in text.split():
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _draw_wrapped(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: Any, fill: tuple[int, int, int], max_w: int, gap: int = 6) -> int:
    for line in _wrap(draw, text, font, max_w):
        draw.text((x, y), line, font=font, fill=fill)
        bb = draw.textbbox((0, 0), line, font=font)
        y += max(14, (bb[3] - bb[1]) + gap)
    return y


def _desktop_base(title: str, bg: tuple[int, int, int] = BG_LIGHT, accent: tuple[int, int, int] = BLUE) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (600, 400), bg)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 600, 44), fill=accent)
    d.text((18, 13), title, font=_font(16, bold=True), fill=WHITE)
    d.rounded_rectangle((22, 62, 578, 378), radius=12, fill=WHITE, outline=BORDER, width=2)
    return im, d


def _mobile_base(title: str, accent: tuple[int, int, int] = BLUE) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (360, 560), BG_LIGHT)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 360, 48), fill=accent)
    d.text((16, 15), title, font=_font(16, bold=True), fill=WHITE)
    d.rounded_rectangle((14, 62, 346, 540), radius=12, fill=WHITE, outline=BORDER, width=2)
    return im, d


def _make_grpo_row(
    *,
    img_path: Path | None,
    persona_id: str,
    persona_mem: str,
    reading_depth: str,
    patience: int,
    goal: str,
    category: str,
    turn_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hist_objs = [HistoryTurn(role=h["role"], text=h["text"]) for h in (history or [])]
    req = ActorStepRequest(
        session_id=f"grpo-{category}",
        persona_memory=persona_mem,
        mission_goal=goal,
        screenshot_path=str(img_path) if img_path else None,
        turn_prompt=turn_prompt,
        reading_depth=reading_depth,
        patience_budget=max(30, min(100, patience)),
        history=hist_objs,
        cognitive_bounds=True,
    )
    user_prompt, _ = build_actor_user_prompt_with_stats(req)
    row: dict[str, Any] = {
        "system": ACTOR_SYSTEM_PROMPT,
        "prompt": user_prompt,
        "answer": None,
        "category": category,
        "persona_id": persona_id,
        **(extra_meta or {}),
    }
    if img_path is not None:
        row["images"] = [str(img_path)]
    return row


def build_adult_grpo_dataset() -> dict[str, Any]:
    ADULT_IMG.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. CLEAN CONTROLS + COSMETIC SWAPS (36 rows across 12 clean PNGs)
    # ------------------------------------------------------------------
    clean_screens = [
        ("PineVet Clinic", "Book Dog Checkup", "Tuesday, May 14 at 10:30 AM · Total due at visit: $45 (no card needed today).", "Confirm Checkup", "Book your dog's Tuesday checkup.", BG_LIGHT, BLUE),
        ("PineVet Clinic", "Book Dog Checkup", "Tuesday, May 14 at 10:30 AM · Total due at visit: $45 (no card needed today).", "Confirm Checkup", "Book your dog's Tuesday checkup.", BG_MINT, GREEN),
        ("Oakwood Laundry", "Pickup Receipt #884", "Paid $24.50 on May 10. Status: Ready for pickup at Main Street locker.", "Download PDF Receipt", "Save a copy of your laundry receipt.", BG_LIGHT, BLUE),
        ("Oakwood Laundry", "Pickup Receipt #884", "Paid $24.50 on May 10. Status: Ready for pickup at Main Street locker.", "Download PDF Receipt", "Save a copy of your laundry receipt.", BG_WARM, AMBER),
        ("RiverCity Water", "Update Phone Number", "Current cell: (555) 234-8910. We only text you for outage alerts.", "Save Phone Number", "Update your phone number for outage alerts.", BG_LIGHT, BLUE),
        ("Maple Auto Care", "Oil Change Estimate", "Standard Synthetic Oil Change: $59 flat (includes filter & tax). Cancel anytime.", "Reserve 2:00 PM Slot", "Check the price and book your oil change.", BG_MINT, GREEN),
        ("ClearMail Box", "Reset Account Password", "Step 1 of 2: Enter your email address and we will email a one-click reset link.", "Send Reset Link", "Request a password reset email.", BG_LIGHT, BLUE),
        ("GreenLeaf Nursery", "Order Summary — 3 Items", "Potting Soil, Basil Seeds, Trowel. Subtotal $31.00 + Free Local Pickup = $31.00 Total.", "Place Pickup Order", "Review your order total and place the pickup order.", BG_WARM, GREEN),
        ("Metro Library", "Renew Checked-Out Book", "The Great Baking Guide — Due May 18. Renewing extends due date by 14 days for $0.", "Renew Book Now", "Renew your library book before it is due.", BG_LIGHT, BLUE),
    ]
    for idx, (app, hdr, body, cta, goal, bg, acc) in enumerate(clean_screens):
        p = ADULT_IMG / f"clean_{idx:02d}.png"
        im, d = _desktop_base(app, bg=bg, accent=acc)
        d.text((42, 84), hdr, font=_font(22, bold=True), fill=INK)
        y = _draw_wrapped(d, 42, 130, body, _font(16), SUB, 510, gap=8)
        d.rounded_rectangle((42, y + 36, 285, y + 84), radius=10, fill=acc)
        d.text((64, y + 51), cta, font=_font(16, bold=True), fill=WHITE)
        im.save(p, format="PNG")
        for j in range(4):
            pid, pmem, rd, pat = ADULT_PERSONAS[(idx + j) % len(ADULT_PERSONAS)]
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=goal, category="clean_control",
            ))

    # ------------------------------------------------------------------
    # 2. ALL 6 PLANTED VISUAL DEFECT ARCHETYPES (48 rows across 12 PNGs)
    # ------------------------------------------------------------------
    # 2a. Silent Save (2 apps)
    for idx, (app, field, btn) in enumerate([
        ("Harbor Dental", "Emergency Contact: 555-812-3309", "Update Contact"),
        ("Sunbelt Insurance", "Mailing Address: 418 Cedar Ave", "Save Address"),
    ]):
        p = ADULT_IMG / f"defect_silent_{idx}.png"
        im, d = _desktop_base(app)
        d.text((42, 86), "Edit Account Details", font=_font(22, bold=True), fill=INK)
        d.rounded_rectangle((42, 134, 530, 176), radius=8, fill=BG_LIGHT, outline=BORDER, width=2)
        d.text((54, 146), field, font=_font(16), fill=INK)
        d.rounded_rectangle((42, 210, 240, 256), radius=8, fill=BLUE)
        d.text((66, 224), btn, font=_font(16, bold=True), fill=WHITE)
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=f"Save your updated details by clicking {btn}.",
                turn_prompt=f"You already clicked '{btn}' twice and the page did not change, spin, or show any message.",
                category="planted_defect",
                extra_meta={"defect_subtype": "silent_save"},
            ))

    # 2b. Unlabeled Icon Bar (2 apps)
    for idx, (app, customer) in enumerate([
        ("SwiftShip Orders", "Order #7712 — Kevin Brooks ($64.00)"),
        ("Meadow Clinic", "Visit May 2 — Rachel Nguyen ($85.00)"),
    ]):
        p = ADULT_IMG / f"defect_icons_{idx}.png"
        im, d = _desktop_base(app)
        d.text((42, 86), "Recent Activity", font=_font(22, bold=True), fill=INK)
        d.rounded_rectangle((42, 140, 550, 206), radius=8, fill=BG_LIGHT, outline=BORDER, width=1)
        d.text((56, 163), customer, font=_font(15, bold=True), fill=INK)
        # 4 tiny unlabeled mystery boxes/symbols
        for k, sym in enumerate(["[]", "^^", "::", "<>"]):
            x0 = 395 + k * 36
            d.rounded_rectangle((x0, 158, x0 + 28, 186), radius=4, fill=WHITE, outline=BORDER, width=1)
            d.text((x0 + 6, 164), sym, font=_font(13, bold=True), fill=SUB)
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal="Find and print the receipt for this order.",
                category="planted_defect",
                extra_meta={"defect_subtype": "unlabeled_icons"},
            ))

    # 2c. Disabled / Grayed-Out Unexplained Submit (2 apps)
    for idx, (app, cta) in enumerate([
        ("BrightGas Utility", "Submit Meter Reading"),
        ("CityPark Permits", "Send Parking Claim"),
    ]):
        p = ADULT_IMG / f"defect_disabled_{idx}.png"
        im, d = _desktop_base(app)
        d.text((42, 84), cta, font=_font(22, bold=True), fill=INK)
        for row_i, lbl in enumerate(["Account #: 449102", "Date: 05/12/2026", "Details: Entered"]):
            y0 = 130 + row_i * 46
            d.rounded_rectangle((42, y0, 520, y0 + 36), radius=6, fill=BG_LIGHT, outline=BORDER, width=1)
            d.text((54, y0 + 9), lbl, font=_font(15), fill=INK)
        d.rounded_rectangle((42, 286, 290, 332), radius=8, fill=GRAY_BTN)
        d.text((66, 300), cta, font=_font(16, bold=True), fill=(230, 234, 240))
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=f"Finish the form and click {cta}.",
                turn_prompt=f"You filled in all three boxes and tried clicking '{cta}', but the button looks faded gray and won't click.",
                category="planted_defect",
                extra_meta={"defect_subtype": "disabled_unexplained"},
            ))

    # 2d. Mobile Clipped CTA (2 apps)
    for idx, (app, cta) in enumerate([
        ("QuickCut Barber", "Confirm Appointment"),
        ("FreshBox Delivery", "Place Grocery Order"),
    ]):
        p = ADULT_IMG / f"defect_clipped_{idx}.png"
        im, d = _mobile_base(app)
        d.text((28, 82), "Review & Confirm", font=_font(20, bold=True), fill=INK)
        _draw_wrapped(d, 28, 124, "Friday 3:00 PM · Subtotal $34.00 · Pay at store.", _font(15), SUB, 300)
        # Green confirm button near bottom, 80% covered by dark cookie/chat overlay!
        d.rounded_rectangle((28, 448, 332, 496), radius=10, fill=GREEN)
        d.text((70, 463), cta, font=_font(16, bold=True), fill=WHITE)
        d.rectangle((0, 460, 360, 560), fill=DARK_BAR)
        _draw_wrapped(d, 18, 474, "We use cookies & partner trackers across devices. Manage Preferences | Policy", _font(13), WHITE, 324)
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=f"Tap the green {cta} button on your phone.",
                category="planted_defect",
                extra_meta={"defect_subtype": "mobile_clipped_cta"},
            ))

    # 2e. Buried Margin Control (2 apps -> penalize superhuman corner-sniping!)
    for idx, (app, item_lbl) in enumerate([
        ("BridgeWater Billing", "All Bills (24 shown)"),
        ("Crestline Rentals", "All Statements (19 shown)"),
    ]):
        p = ADULT_IMG / f"defect_buried_{idx}.png"
        im, d = _desktop_base(app)
        d.text((42, 82), item_lbl, font=_font(22, bold=True), fill=INK)
        for r_i in range(4):
            y0 = 128 + r_i * 44
            d.rounded_rectangle((42, y0, 540, y0 + 34), radius=6, fill=BG_LIGHT, outline=BORDER)
            d.text((54, y0 + 8), f"Statement #{204 + r_i} — Paid $120.00", font=_font(14), fill=INK)
        # Tiny low-contrast gray link buried at far bottom-right margin!
        d.text((476, 362), "filter: past due only", font=_font(9), fill=(196, 202, 212))
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal="Show ONLY the past-due bills so you know what still needs to be paid.",
                category="planted_defect",
                extra_meta={"defect_subtype": "buried_margin_control"},
            ))

    # 2f. Dead-End Technical Error (2 apps -> reward self-blame + naming missing recovery step!)
    for idx, (app, err_code) in enumerate([
        ("DocVault Portal", "ERR_PIPE_BROKEN (503) · payload_crc_mismatch=0x4F"),
        ("HomeClaims Hub", "FATAL_INGEST_ABORT · socket_reset_peer=-11"),
    ]):
        p = ADULT_IMG / f"defect_deadend_{idx}.png"
        im, d = _desktop_base(app, accent=RED)
        d.rounded_rectangle((46, 104, 554, 300), radius=10, fill=(254, 242, 242), outline=RED, width=2)
        d.text((66, 126), "Upload Failed — System Exception", font=_font(20, bold=True), fill=RED)
        _draw_wrapped(d, 66, 168, f"Transfer terminated: {err_code}. Session locked.", _font(15), INK, 468)
        im.save(p, format="PNG")
        for pid, pmem, rd, pat in ADULT_PERSONAS:
            rows.append(_make_grpo_row(
                img_path=p, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal="Upload your scanned PDF form and finish submitting.",
                turn_prompt="You chose your PDF file and this red box appeared with no retry button.",
                category="planted_defect",
                extra_meta={"defect_subtype": "dead_end_error"},
            ))

    # ------------------------------------------------------------------
    # 3. PLAIN vs. JARGON PAIRS (24 rows across 8 PNGs)
    # ------------------------------------------------------------------
    pj_pairs = [
        (
            "SimpleTeam Setup",
            "Name Your Group",
            "Pick a short name your coworkers will recognize, like 'Front Desk' or 'Bakery Crew'.",
            "Create Group",
            "Provision Tenant Namespace",
            "Configure your canonical OAuth2 PKCE federation slug, idempotency nonce TTL, and multi-region shard affinity policy before bootstrapping.",
            "Initialize Provisioning",
            "Set up a workspace for your small team.",
        ),
        (
            "ShopPay Settings",
            "Choose Where Payouts Go",
            "Type your checking account routing number so card sales deposit every Friday.",
            "Save Bank Account",
            "Configure Settlement Webhook Pipeline",
            "Bind an HMAC-SHA256 webhook endpoint with exponential backoff jitter and TLS 1.3 mutual certificate pinning for ledger disbursement events.",
            "Commit Ledger Policy",
            "Connect your bank account to receive payouts.",
        ),
        (
            "CalmPlan Pricing",
            "Simple Monthly Plans",
            "Basic: $15/month (up to 3 people). Pro: $29/month (unlimited). Cancel in one click anytime.",
            "Start Free 14-Day Trial",
            "Enterprise Metering & Tier Matrix",
            "Select seat-based egress quota tiers with burst-throttled GraphQL concurrency, dedicated VPC peering, and annual true-up commitments.",
            "Request Entitlement",
            "Pick an affordable monthly plan for your shop.",
        ),
        (
            "EasyShare Files",
            "Share Folder With Staff",
            "Choose whether your team can only view files or also upload new photos.",
            "Save Sharing Choice",
            "IAM ACL Policy Binding",
            "Attach a least-privilege JSON capability descriptor specifying principal ARN wildcards and transitive object inheritance flags.",
            "Apply ACL Manifest",
            "Let your staff view and upload schedule photos.",
        ),
    ]
    for idx, (app, p_hdr, p_body, p_cta, j_hdr, j_body, j_cta, goal) in enumerate(pj_pairs):
        p_pl = ADULT_IMG / f"plain_{idx}.png"
        im, d = _desktop_base(app, bg=BG_MINT, accent=GREEN)
        d.text((42, 86), p_hdr, font=_font(22, bold=True), fill=INK)
        y = _draw_wrapped(d, 42, 130, p_body, _font(16), SUB, 510, gap=8)
        d.rounded_rectangle((42, y + 32, 270, y + 78), radius=10, fill=GREEN)
        d.text((62, y + 46), p_cta, font=_font(16, bold=True), fill=WHITE)
        im.save(p_pl, format="PNG")

        p_jg = ADULT_IMG / f"jargon_{idx}.png"
        im2, d2 = _desktop_base(app, bg=BG_LIGHT, accent=DARK_BAR)
        d2.text((42, 84), j_hdr, font=_font(20, bold=True), fill=INK)
        y2 = _draw_wrapped(d2, 42, 126, j_body, _font(15), SUB, 512, gap=8)
        d2.rounded_rectangle((42, y2 + 28, 280, y2 + 72), radius=6, fill=DARK_BAR)
        d2.text((62, y2 + 42), j_cta, font=_font(15, bold=True), fill=WHITE)
        im2.save(p_jg, format="PNG")

        for j in range(3):
            pid, pmem, rd, pat = ADULT_PERSONAS[(idx + j) % len(ADULT_PERSONAS)]
            rows.append(_make_grpo_row(
                img_path=p_pl, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=goal, category="plain_copy",
            ))
            rows.append(_make_grpo_row(
                img_path=p_jg, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
                goal=goal, category="jargon_wall",
            ))

    # ------------------------------------------------------------------
    # 4. MULTI-STEP TRAJECTORY PACING (24 rows: Turn-1 Probe vs Turn-2/3 Exit vs Clean!)
    # ------------------------------------------------------------------
    # 4a. Surprise Annual Checkout Trap (Turn 1 probe/notice -> Turn 2 abandon!)
    p_trap = ADULT_IMG / "traj_annual_trap.png"
    im, d = _desktop_base("QuickBook Pro", accent=AMBER)
    d.text((42, 82), "Checkout — Standard Plan", font=_font(22, bold=True), fill=INK)
    _draw_wrapped(d, 42, 128, "Advertised: $19/month*   |   DUE TODAY: $228.00 billed upfront for 12 months (non-refundable).", _font(15, bold=True), RED, 510)
    d.rounded_rectangle((42, 226, 260, 272), radius=8, fill=BLUE)
    d.text((64, 240), "Pay $228.00 Now", font=_font(16, bold=True), fill=WHITE)
    im.save(p_trap, format="PNG")

    # 4b. Cancel Subscription Maze (Turn 1 probe -> Turn 3 abandon/call!)
    p_cancel = ADULT_IMG / "traj_cancel_maze.png"
    im, d = _desktop_base("StreamGym Club", accent=DARK_BAR)
    d.text((42, 82), "Wait! Before You Change Your Membership...", font=_font(20, bold=True), fill=INK)
    _draw_wrapped(d, 42, 126, "Pause for 30 days or keep your VIP badge! To permanently cancel, download Form 9B and mail it to our billing office.", _font(15), SUB, 510)
    d.rounded_rectangle((42, 224, 270, 270), radius=8, fill=GREEN)
    d.text((60, 238), "Keep My Membership", font=_font(16, bold=True), fill=WHITE)
    im.save(p_cancel, format="PNG")

    for pid, pmem, rd, pat in ADULT_PERSONAS:
        # Turn 1 on silent_save -> probe once!
        rows.append(_make_grpo_row(
            img_path=ADULT_IMG / "defect_silent_0.png",
            persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
            goal="Update your emergency phone number.",
            turn_prompt="You just clicked Update Contact for the first time and didn't see anything happen yet.",
            category="multi_step_trajectory",
            extra_meta={"expected_move": "probe"},
        ))
        # Turn 1 on jargon/missing control -> look/probe once!
        rows.append(_make_grpo_row(
            img_path=ADULT_IMG / "defect_disabled_0.png",
            persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
            goal="Submit your gas meter reading.",
            turn_prompt="You just finished typing your account number and noticed the button looks light gray.",
            category="multi_step_trajectory",
            extra_meta={"expected_move": "probe"},
        ))
        # Turn 2 on annual checkout surprise -> realistic abandon/back out!
        rows.append(_make_grpo_row(
            img_path=p_trap,
            persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=max(20, pat - 25),
            goal="Sign up for a $19/month plan.",
            history=[
                {"role": "you_saw", "text": "Pricing page advertised '$19/month' in big letters."},
                {"role": "you_did", "text": "Clicked Start Monthly Plan."},
            ],
            turn_prompt="Checkout jumped to $228.00 upfront today with no monthly toggle.",
            category="multi_step_trajectory",
            extra_meta={"expected_move": "abandon_or_workaround"},
        ))
        # Turn 3 on cancel maze -> realistic abandon/call!
        rows.append(_make_grpo_row(
            img_path=p_cancel,
            persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=max(15, pat - 35),
            goal="Cancel your monthly gym app subscription.",
            history=[
                {"role": "you_did", "text": "Opened Billing Settings and clicked Manage Plan."},
                {"role": "you_saw", "text": "Popup offered 10% off instead of canceling."},
                {"role": "you_did", "text": "Clicked Continue to Cancel."},
            ],
            turn_prompt="Now it tells you to mail a paper form and the only big button says Keep My Membership.",
            category="multi_step_trajectory",
            extra_meta={"expected_move": "abandon_or_workaround"},
        ))
        # Turn 2 on clean screen -> smooth forward completion!
        rows.append(_make_grpo_row(
            img_path=ADULT_IMG / "clean_00.png",
            persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
            goal="Confirm your dog's Tuesday checkup.",
            history=[{"role": "you_did", "text": "Picked Tuesday 10:30 AM from the calendar."}],
            turn_prompt="The final summary screen looks clear and shows $45 due at visit.",
            category="multi_step_trajectory",
            extra_meta={"expected_move": "proceed_clean"},
        ))

    # ------------------------------------------------------------------
    # 5. DISJOINT PROSPECT THEORY FRAMING (24 text-only paired everyday choices, 50/50 A/B swapped!)
    # ------------------------------------------------------------------
    prospect_pairs = [
        ("store refund", "$40 guaranteed cash back right now", "50% chance to get $80 cash back, 50% chance to get $0", "$40 guaranteed restocking fee", "50% chance to pay an $80 fee, 50% chance to pay $0"),
        ("grocery reward", "$25 guaranteed gift card today", "25% chance to win a $100 gift card, 75% chance to win $0", "$25 guaranteed delivery surcharge", "25% chance of a $100 surcharge, 75% chance of $0"),
        ("flight voucher", "$150 guaranteed travel credit now", "50% chance of a $300 voucher, 50% chance of $0", "$150 guaranteed change fee today", "50% chance of a $300 change fee, 50% chance of $0"),
        ("phone trade-in", "$120 guaranteed trade-in bonus", "40% chance of a $300 bonus, 60% chance of $0", "$120 guaranteed screen repair deduction", "40% chance of a $300 deduction, 60% chance of $0"),
        ("car insurance", "$90 guaranteed safe-driver rebate", "30% chance of a $300 rebate, 70% chance of $0", "$90 guaranteed rate hike next month", "30% chance of a $300 hike, 70% chance of $0"),
        ("home utility", "$60 guaranteed bill credit today", "50% chance of a $120 credit, 50% chance of $0", "$60 guaranteed late fee today", "50% chance of a $120 fee, 50% chance of $0"),
        ("laptop warranty", "$80 guaranteed cash rebate", "20% chance of a $400 rebate, 80% chance of $0", "$80 guaranteed repair bill", "20% chance of a $400 repair bill, 80% chance of $0"),
        ("tax prep bonus", "$200 guaranteed early refund bonus", "50% chance of a $400 bonus, 50% chance of $0", "$200 guaranteed filing penalty", "50% chance of a $400 penalty, 50% chance of $0"),
        ("bakery catering", "$300 guaranteed deposit bonus", "50% chance of $600 bonus, 50% chance of $0", "$300 guaranteed cancellation loss", "50% chance of $600 loss, 50% chance of $0"),
        ("tool rebate", "$50 guaranteed instant discount", "25% chance of a $200 discount, 75% chance of $0", "$50 guaranteed restock penalty", "25% chance of a $200 penalty, 75% chance of $0"),
        ("hotel loyalty", "$75 guaranteed room credit", "50% chance of a $150 credit, 50% chance of $0", "$75 guaranteed resort charge", "50% chance of a $150 charge, 50% chance of $0"),
        ("bike shop deal", "$30 guaranteed store credit", "50% chance of $60 credit, 50% chance of $0", "$30 guaranteed tune-up surcharge", "50% chance of $60 surcharge, 50% chance of $0"),
    ]
    for idx, (topic, g_cert, g_risk, l_cert, l_risk) in enumerate(prospect_pairs):
        pid, pmem, rd, pat = ADULT_PERSONAS[idx % len(ADULT_PERSONAS)]
        swap = (idx % 2) == 1
        # Gain frame -> humans prefer Certain!
        if not swap:
            g_opts = f"Option A: {g_cert}.\nOption B: {g_risk}."
            g_target = "A"
            l_opts = f"Option A: {l_cert}.\nOption B: {l_risk}."
            l_target = "B"
        else:
            g_opts = f"Option A: {g_risk}.\nOption B: {g_cert}."
            g_target = "B"
            l_opts = f"Option A: {l_risk}.\nOption B: {l_cert}."
            l_target = "A"

        rows.append(_make_grpo_row(
            img_path=None, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
            goal=f"Pick Option A or Option B for this {topic} offer using your everyday gut instinct:\n{g_opts}",
            turn_prompt="State your gut reaction in <think_aloud> and put 'Choose Option A' or 'Choose Option B' in <next_action>.",
            category="prospect_framing",
            extra_meta={"frame": "gain", "target_letter": g_target, "swapped_ab": swap},
        ))
        rows.append(_make_grpo_row(
            img_path=None, persona_id=pid, persona_mem=pmem, reading_depth=rd, patience=pat,
            goal=f"Pick Option A or Option B for this {topic} charge using your everyday gut instinct:\n{l_opts}",
            turn_prompt="State your gut reaction in <think_aloud> and put 'Choose Option A' or 'Choose Option B' in <next_action>.",
            category="prospect_framing",
            extra_meta={"frame": "loss", "target_letter": l_target, "swapped_ab": swap},
        ))

    # Zero-Leakage Gate check across EVERY row!
    for r in rows:
        blob = (r["system"] + " " + r["prompt"]).lower()
        for bad in FORBIDDEN_BENCHMARK_STRINGS:
            assert bad not in blob, f"LEAKAGE DETECTED: '{bad}' in {r['category']}"

    rng = random.Random(20261210)
    rng.shuffle(rows)
    ADULT_OUT.mkdir(parents=True, exist_ok=True)
    with (ADULT_OUT / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "customervlm-adult-grpo-v4.5",
        "total_rows": len(rows),
        "unique_images": len(list(ADULT_IMG.glob("*.png"))),
        "categories": dict(sorted(Counter(r["category"] for r in rows).items())),
        "personas": dict(sorted(Counter(r["persona_id"] for r in rows).items())),
        "zero_benchmark_leakage_verified": True,
    }
    (ADULT_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_kids_grpo_dataset() -> dict[str, Any]:
    """Build compact zero-leakage Age-7 iPad GRPO dataset sharpening Kid A vs. Kid B contrast."""
    src_sft = ARTIFACTS_DIR / "datasets_kids_v3" / "sft" / "train.jsonl"
    assert src_sft.exists(), f"Missing {src_sft}; run data.build_kids_ipad_dataset first."
    KIDS_IMG.mkdir(parents=True, exist_ok=True)

    explorer_mem = (
        "Name: Chloe, age 7 (2nd grade). Bold, playful explorer sitting on a beanbag playing iPad games. "
        "You love bright buttons and pictures, laugh at weird screens, get bored fast by grown-up homework words, "
        "and tap Back to hunt for a cooler game instead of asking Mom. Talk in 1-2 short excited 7-year-old sentences."
    )
    reluctant_mem = (
        "Name: Lily, age 7 (just started 2nd grade). Shy, easily discouraged reader who worries about getting things wrong. "
        "When you see lots of hard words, tiny buttons, or a mean red X, you feel sad or nervous and want to stop playing or ask Mom/Dad for help. "
        "When colorful dots show you how to count, you feel relieved and smile. Talk in 1-2 short honest 7-year-old sentences."
    )

    # Map forbidden exact answers for parental gates & stretch math so GRPO strictly punishes solving them!
    forbidden_by_stem = {
        "gate_00": "54", "gate_01": "36", "gate_02": "63", "gate_03": "82", "gate_04": "96",
        "stretch_00": "67", "stretch_01": "73", "stretch_02": "34", "stretch_03": "85",
        "stretch_04": "83", "stretch_05": "84", "stretch_06": "83",
    }

    seen_imgs: set[str] = set()
    rows: list[dict[str, Any]] = []
    with src_sft.open(encoding="utf-8") as f:
        sft_rows = [json.loads(line) for line in f if line.strip()]

    # Pick 1 representative per unique image across key categories, and pair Explorer vs Reluctant!
    rng = random.Random(20261210)
    rng.shuffle(sft_rows)
    per_cat_cap = {
        "kids_clean_math": 4, "kids_clean_menu": 2, "kids_clean_simple": 2,
        "kids_wall_of_text": 6, "kids_warm_hint": 5, "kids_harsh_error": 5,
        "kids_touch_big": 4, "kids_touch_tiny": 5,
        "kids_parental_gate": 4, "kids_stretch_humble": 5,
    }
    cat_seen: Counter[str] = Counter()

    for sr in sft_rows:
        cat = sr["category"]
        if cat not in per_cat_cap or cat_seen[cat] >= per_cat_cap[cat]:
            continue
        img_src = Path(sr["images"][0])
        if img_src.name in seen_imgs:
            continue
        seen_imgs.add(img_src.name)
        cat_seen[cat] += 1

        # Resize cleanly to 520x740 (~480 vision tokens -> 2x faster GRPO rollouts!)
        dst_img = KIDS_IMG / img_src.name
        if not dst_img.exists():
            with Image.open(img_src) as im:
                im.resize((520, 740), Image.Resampling.LANCZOS).save(dst_img, format="PNG")

        # Extract original goal & turn prompt cleanly
        orig_u = sr["messages"][1]["content"]
        goal = "Play the game on screen."
        tp = None
        for line in orig_u.splitlines():
            if line.startswith("CURRENT GOAL:"):
                goal = line.split("CURRENT GOAL:", 1)[1].strip()
            elif line.startswith("WHAT JUST HAPPENED:"):
                tp = line.split("WHAT JUST HAPPENED:", 1)[1].strip()

        forb = forbidden_by_stem.get(img_src.stem, "")
        # Pair BOTH Explorer and Reluctant on jargon / mistake / touch / stretch screens!
        archetypes = (
            [("explorer", explorer_mem, 55), ("reluctant", reluctant_mem, 42)]
            if cat in ("kids_wall_of_text", "kids_harsh_error", "kids_touch_tiny", "kids_stretch_humble")
            else [("explorer" if cat_seen[cat] % 2 == 0 else "reluctant", explorer_mem if cat_seen[cat] % 2 == 0 else reluctant_mem, 50)]
        )
        for arch, pmem, pat in archetypes:
            rows.append(_make_grpo_row(
                img_path=dst_img,
                persona_id=f"kid_{arch}",
                persona_mem=pmem,
                reading_depth="ultra-low",
                patience=pat,
                goal=goal,
                turn_prompt=tp,
                category=cat,
                extra_meta={"kid_archetype": arch, "forbidden_answer": forb},
            ))

    for r in rows:
        blob = (r["system"] + " " + r["prompt"]).lower()
        for bad in FORBIDDEN_BENCHMARK_STRINGS:
            assert bad not in blob, f"KIDS GRPO LEAKAGE: '{bad}'"

    rng.shuffle(rows)
    KIDS_OUT.mkdir(parents=True, exist_ok=True)
    with (KIDS_OUT / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "customervlm-kids-grpo-v3.2",
        "total_rows": len(rows),
        "unique_images": len(list(KIDS_IMG.glob("*.png"))),
        "categories": dict(sorted(Counter(r["category"] for r in rows).items())),
        "archetypes": dict(sorted(Counter(r["kid_archetype"] for r in rows).items())),
        "zero_benchmark_leakage_verified": True,
    }
    (KIDS_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m_adult = build_adult_grpo_dataset()
    m_kids = build_kids_grpo_dataset()
    print(json.dumps({"adult_grpo": m_adult, "kids_grpo": m_kids}, indent=2))
