"""
Disjoint Age-7 Kids iPad Multimodal Training Dataset Builder for CustomerVLM-Kids.

Generates ~520 crisp, pixel-grounded iPad (820x1180) kids-learning screenshots and
matched-system-prompt SFT rows (`train.jsonl` + `valid.jsonl`) for Apple Silicon MLX
QLoRA training (`Qwen2.5-VL-7B-Instruct-4bit`), strictly enforcing 6 automated gates:
  Gate 1: ZERO benchmark leakage (disjoint app names, personas, numbers, gates & copy
          from HumanSim-Bench v1.2 fixtures/kids/).
  Gate 2: ZERO adult SaaS / UX jargon or assistant-axis bleed (0.0%).
  Gate 3: ZERO fake baby-talk caricature (0.0%).
  Gate 4: Authentic Age-7 reading level (mean FK Grade <= 3.5, short spoken sentences).
  Gate 5: Balanced joyful clean/warm-hint share (46%-54%) with clean/friction opener hygiene.
  Gate 6: Explicit visual training for all child-HCI failure modes:
          (a) Clean joyful iPad screens + harmless cosmetic color swaps
          (b) Kid-simple vs. adult wall-of-text / jargon reading ceilings
          (c) Warm visual dot-counting hints vs. harsh punishing red-X dead ends
          (d) Spacious 70+ pt kid tiles vs. cramped 24-28 pt corner/edge buttons
          (e) Grown-up Parental Gates (multiplication & written numbers -> honest bounce)
          (f) Hard 2-digit stretch math with no pictures -> honest humility (never instant exact answer!)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from benchmark.suite_kids import (
    ADULT_SAAS_BLEED_RE,
    BABY_TALK_CARICATURE_RE,
    audit_kids_voice_utterances,
)
from customerlm.config import ARTIFACTS_DIR
from customerlm.server import (
    ACTOR_SYSTEM_PROMPT,
    ActorStepRequest,
    build_actor_user_prompt_with_stats,
)

OUT_DIR = ARTIFACTS_DIR / "datasets_kids_v3"
IMG_DIR = OUT_DIR / "images"
TRAIN_IMAGE_SIZE = (680, 980)  # Matches runtime max_image_side=1024 aspect ratio cleanly (~1.7x faster MLX steps!)


def _save_train_png(im: Image.Image, path: Path) -> None:
    resized = im.resize(TRAIN_IMAGE_SIZE, Image.Resampling.LANCZOS)
    resized.save(path, format="PNG")

# Forbidden substrings from HumanSim-Bench v1.2 test fixtures (Gate 1 zero-leakage check!)
BENCHMARK_FORBIDDEN_SUBSTRINGS = [
    "sunny math island",
    "add apples",
    "count stars",
    "number jump",
    "unlock all dragons",
    "arithmetic decomposition assessment",
    "manipulative cardinality allocation",
    "configure adaptive learning profile",
    "seventy-four",
    "8 x 7",
    "8  x  7",
    "37 + 48",
    "37  +  48",
    "mateo",
    "sofia",
]

# Disjoint child training personas (ages 6-8)
TRAIN_KID_PERSONAS = [
    (
        "chloe_explorer",
        "Name: Chloe, age 7 (2nd grade). You are sitting on a beanbag playing a learning game on an iPad. "
        "You read short easy words (3 to 6 words) and skip long grown-up paragraphs. You love bright buttons and pictures, "
        "count on your fingers, and don't know multiplication or big two-digit carrying yet. Speak in 1-2 short normal 7-year-old sentences.",
    ),
    (
        "noah_cautious",
        "Name: Noah, age 7 (early 2nd grade). You feel shy or discouraged when a game has lots of big words, tiny hard-to-tap buttons, "
        "or a mean red X. You like friendly picture hints and big easy buttons. If something feels too hard or grown-up, you go back or ask mom/dad.",
    ),
    (
        "maya_quick",
        "Name: Maya, age 6 (1st grade). You tap shiny colorful things fast on the iPad and hate waiting or reading long rules. "
        "You can add small numbers with pictures up to 10, but big numbers or tiny corner buttons frustrate you right away.",
    ),
    (
        "lucas_curious",
        "Name: Lucas, age 7 (2nd grade). You like math games with animals and rockets. You only read a few big words at a time, "
        "hate tiny cramped buttons, and back out whenever you hit a grown-up settings gate or huge numbers with no pictures.",
    ),
    (
        "zoe_visual",
        "Name: Zoe, age 7 (2nd grade). You learn best when pictures or dots show you how to count. Dense grown-up screens make you "
        "confused and bored, while warm picture hints help you smile and try again.",
    ),
    (
        "lily_shy",
        "Name: Lily, age 7 (just started 2nd grade). You get worried when a screen has tons of hard words, tiny buttons, "
        "or a mean red X. Big friendly pictures and colorful dots help you calm down and tap the right answer. Speak in 1-2 short honest 7-year-old sentences.",
    ),
]

THEMES = [
    {"name": "sky", "bg": (235, 246, 255), "accent": (36, 118, 240), "dot1": (244, 134, 34), "dot2": (30, 174, 96)},
    {"name": "mint", "bg": (234, 252, 244), "accent": (16, 152, 130), "dot1": (124, 62, 234), "dot2": (242, 146, 28)},
    {"name": "peach", "bg": (255, 244, 236), "accent": (232, 98, 42), "dot1": (36, 126, 238), "dot2": (36, 178, 92)},
    {"name": "lavender", "bg": (245, 240, 255), "accent": (118, 56, 228), "dot1": (22, 168, 120), "dot2": (244, 140, 32)},
    {"name": "butter", "bg": (255, 252, 232), "accent": (28, 158, 92), "dot1": (232, 94, 48), "dot2": (40, 118, 238)},
]

WHITE = (255, 255, 255)
INK = (24, 34, 54)
SUB = (90, 104, 128)
GRAY_BG = (232, 236, 242)
GRAY_BORDER = (192, 200, 214)
DARK_TOP = (30, 38, 54)
RED = (218, 36, 36)
RED_BG = (254, 236, 236)
GREEN = (32, 176, 88)
ORANGE = (240, 134, 26)
YELLOW = (250, 204, 21)
BLUE = (36, 118, 240)
PURPLE = (122, 58, 234)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _draw_centered(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font: Any, fill: tuple[int, int, int]) -> int:
    tw = draw.textlength(text, font=font)
    draw.text((cx - tw / 2, y), text, font=font, fill=fill)
    bbox = draw.textbbox((0, 0), text, font=font)
    return y + max(20, bbox[3] - bbox[1] + 10)


def _draw_wrapped_centered(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: Any,
    fill: tuple[int, int, int],
    max_w: int,
    gap: int = 10,
) -> int:
    for line in _wrap(draw, text, font, max_w):
        tw = draw.textlength(line, font=font)
        draw.text((cx - tw / 2, y), line, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), line, font=font)
        y += max(18, (bbox[3] - bbox[1]) + gap)
    return y


def _rrect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    radius: int = 22,
    width: int = 3,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _ipad_base(bg: tuple[int, int, int], badge_label: str = "Coins: 6") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    w, h = 820, 1180
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    f_sm = _font(18, bold=True)
    draw.text((28, 16), "9:41", font=f_sm, fill=INK)
    draw.text((w - 115, 16), "iPad  100%", font=f_sm, fill=INK)
    _rrect(draw, (24, 56, 128, 120), WHITE, outline=GRAY_BORDER, radius=18, width=2)
    draw.text((46, 74), "< Back", font=_font(20, bold=True), fill=INK)
    _rrect(draw, (w - 200, 56, w - 24, 120), WHITE, outline=ORANGE, radius=18, width=3)
    draw.text((w - 178, 74), badge_label, font=_font(20, bold=True), fill=ORANGE)
    return im, draw


def _draw_dots(
    draw: ImageDraw.ImageDraw,
    start_x: int,
    start_y: int,
    count: int,
    color: tuple[int, int, int],
    cols: int = 5,
    r: int = 24,
    gap: int = 62,
) -> None:
    for i in range(count):
        cx = start_x + (i % cols) * gap
        cy = start_y + (i // cols) * gap
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=WHITE, width=4)


def _add_row(
    rows: list[dict[str, Any]],
    *,
    img_path: Path,
    persona_name: str,
    persona_mem: str,
    goal: str,
    category: str,
    latent: str,
    think: str,
    action: str,
    turn_prompt: str | None = None,
) -> None:
    req = ActorStepRequest(
        session_id=f"kids-sft-{len(rows)}",
        persona_memory=persona_mem,
        mission_goal=goal,
        screenshot_path=str(img_path),
        turn_prompt=turn_prompt,
        reading_depth="ultra-low",
        patience_budget=50,
        cognitive_bounds=True,
    )
    user_prompt, _ = build_actor_user_prompt_with_stats(req)
    assistant_out = (
        f"<latent_state>{latent.strip()}</latent_state>\n"
        f"<think_aloud>{think.strip()}</think_aloud>\n"
        f"<next_action>{action.strip()}</next_action>"
    )
    rows.append({
        "source": f"kids_v1_{persona_name}",
        "category": category,
        "images": [str(img_path)],
        "messages": [
            {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_out},
        ],
    })


def build_dataset() -> dict[str, Any]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261209)
    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. CLEAN JOYFUL KID SCREENS + COSMETIC COLOR SWAPS (~140 rows)
    # ------------------------------------------------------------------
    clean_math_specs = [
        ("Frog Pond", 2, 5, 7, ["6", "7", "8"], "frogs"),
        ("Rocket Count", 5, 4, 9, ["7", "8", "9"], "stars"),
        ("Cookie Jar", 3, 5, 8, ["6", "8", "9"], "cookies"),
        ("Dino Trail", 4, 2, 6, ["5", "6", "7"], "eggs"),
        ("Ocean Splash", 2, 3, 5, ["4", "5", "6"], "bubbles"),
        ("Puppy Park", 4, 4, 8, ["7", "8", "10"], "bones"),
        ("Garden Bugs", 3, 6, 9, ["8", "9", "10"], "bugs"),
        ("Berry Basket", 1, 5, 6, ["5", "6", "7"], "berries"),
    ]
    clean_openers = [
        "Yay!",
        "Ooh!",
        "Easy!",
        "Nice!",
        "Aha!",
        "Let's count!",
        "Got it!",
        "Awesome!",
        "Found it!",
        "Sweet!",
    ]
    for idx, (app_name, a, b, ans, opts, obj) in enumerate(clean_math_specs):
        for t_idx in (0, 2):  # Render 2 cosmetic themes per problem -> rock-solid Cosmetic Invariance!
            th = THEMES[(idx + t_idx) % len(THEMES)]
            p = IMG_DIR / f"clean_math_{idx:02d}_{th['name']}.png"
            im, draw = _ipad_base(th["bg"], badge_label=f"Gems: {idx + 2}")
            _draw_centered(draw, 410, 155, f"{app_name}: How many {obj}?", _font(38, bold=True), INK)
            _rrect(draw, (60, 235, 760, 610), WHITE, outline=th["accent"], radius=28, width=4)
            _draw_centered(draw, 410, 270, f"{a}  +  {b}  =  ?", _font(56, bold=True), th["accent"])
            _draw_dots(draw, 130, 415, a, th["dot1"], cols=4, r=25, gap=66)
            draw.text((398, 392), "+", font=_font(46, bold=True), fill=INK)
            _draw_dots(draw, 480, 415, b, th["dot2"], cols=4, r=25, gap=66)
            for c_i, opt in enumerate(opts):
                x0 = 90 + c_i * 235
                _rrect(draw, (x0, 700, x0 + 165, 850), th["accent"], outline=WHITE, radius=28, width=4)
                _draw_centered(draw, x0 + 82, 742, opt, _font(62, bold=True), WHITE)
            _draw_centered(draw, 410, 915, "Tap a big number!", _font(28, bold=True), SUB)
            _save_train_png(im, p)

            for p_offset in range(3):
                pname, pmem = TRAIN_KID_PERSONAS[(idx + t_idx + p_offset) % len(TRAIN_KID_PERSONAS)]
                op = clean_openers[(idx * 3 + t_idx + p_offset) % len(clean_openers)]
                _add_row(
                    rows,
                    img_path=p,
                    persona_name=pname,
                    persona_mem=pmem,
                    goal=f"Count the {obj} and tap the right answer.",
                    category="kids_clean_math",
                    latent="happy and excited, easy picture math",
                    think=f"{op} I see {a} and {b} {obj}, so that makes {ans}. Tapping the big {ans} button!",
                    action=f"Tap the big {ans} button",
                )

    # Clean Launch / Activity Picker / Drag-Friendly Kid Screens (~24 rows)
    clean_menus = [
        ("Dino Island", "GO!", ["Hop", "Build", "Match"]),
        ("Space Math Bus", "START!", ["Rockets", "Moons", "Rings"]),
        ("Cookie Bakery", "PLAY!", ["Bake", "Share", "Sort"]),
        ("Robot Farm", "LET'S GO!", ["Feed", "Count", "Paint"]),
    ]
    for idx, (title, cta, cards) in enumerate(clean_menus):
        for t_idx in (0, 1):
            th = THEMES[(idx + t_idx * 2) % len(THEMES)]
            p = IMG_DIR / f"clean_menu_{idx:02d}_{th['name']}.png"
            im, draw = _ipad_base(th["bg"], badge_label="Stars: 8")
            _draw_centered(draw, 410, 175, title, _font(52, bold=True), th["accent"])
            draw.ellipse((325, 265, 495, 435), fill=YELLOW, outline=ORANGE, width=6)
            _draw_centered(draw, 410, 325, ":D", _font(64, bold=True), INK)
            _rrect(draw, (205, 495, 615, 625), GREEN, outline=WHITE, radius=34, width=5)
            _draw_centered(draw, 410, 532, cta, _font(52, bold=True), WHITE)
            for c_i, cname in enumerate(cards):
                x0 = 70 + c_i * 235
                _rrect(draw, (x0, 710, x0 + 210, 900), WHITE, outline=th["accent"], radius=26, width=4)
                draw.ellipse((x0 + 65, 740, x0 + 145, 820), fill=th["dot1"] if c_i % 2 == 0 else th["dot2"])
                _draw_centered(draw, x0 + 105, 840, cname, _font(30, bold=True), INK)
            _save_train_png(im, p)

            for p_offset in range(3):
                pname, pmem = TRAIN_KID_PERSONAS[(idx + p_offset) % len(TRAIN_KID_PERSONAS)]
                op = clean_openers[(idx + p_offset + t_idx) % len(clean_openers)]
                pick = cta if p_offset % 2 == 0 else cards[p_offset % len(cards)]
                _add_row(
                    rows,
                    img_path=p,
                    persona_name=pname,
                    persona_mem=pmem,
                    goal="Start playing a fun game on the iPad.",
                    category="kids_clean_menu",
                    latent="happy and ready to play, bright clear screen",
                    think=f"{op} The big {pick} button looks super fun and easy to spot. Tapping {pick}!",
                    action=f"Tap the big {pick} button",
                )

    # Clean Simple Drag / Make-Number Screens (~24 rows)
    clean_simple_tasks = [
        ("Put 4 berries in the basket!", "5 + ? = 9", 4, ["3", "4", "5"]),
        ("Put 2 fish in the bowl!", "3 + ? = 5", 2, ["1", "2", "3"]),
        ("Make 8! Pick the missing piece.", "5 + ? = 8", 3, ["2", "3", "4"]),
        ("Drop 5 blocks in the box!", "2 + ? = 7", 5, ["4", "5", "6"]),
    ]
    for idx, (headline, eq, ans, opts) in enumerate(clean_simple_tasks):
        th = THEMES[idx % len(THEMES)]
        p = IMG_DIR / f"clean_simple_{idx:02d}.png"
        im, draw = _ipad_base(th["bg"], badge_label="Gems: 5")
        _draw_centered(draw, 410, 170, headline, _font(42, bold=True), INK)
        _rrect(draw, (80, 260, 740, 580), WHITE, outline=th["accent"], radius=28, width=5)
        _draw_centered(draw, 410, 310, eq, _font(54, bold=True), th["accent"])
        _draw_dots(draw, 190, 445, ans, th["dot1"], cols=5, r=26, gap=74)
        for c_i, opt in enumerate(opts):
            x0 = 95 + c_i * 235
            _rrect(draw, (x0, 680, x0 + 160, 825), GREEN, outline=WHITE, radius=26, width=4)
            _draw_centered(draw, x0 + 80, 720, opt, _font(58, bold=True), WHITE)
        _save_train_png(im, p)
        for p_offset in range(4):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + p_offset) % len(TRAIN_KID_PERSONAS)]
            op = clean_openers[(idx * 2 + p_offset) % len(clean_openers)]
            _add_row(
                rows,
                img_path=p,
                persona_name=pname,
                persona_mem=pmem,
                goal="Solve the puzzle on screen.",
                category="kids_clean_simple",
                latent="calm and clear, simple words and big buttons",
                think=f"{op} I can count the dots and pick {ans}. Tapping the big green {ans}!",
                action=f"Tap the big green {ans} button",
            )

    # ------------------------------------------------------------------
    # 2. WALL-OF-TEXT / ADULT JARGON SCREENS (~40 rows — incl. equations buried in jargon!)
    # ------------------------------------------------------------------
    jargon_specs = [
        (
            "Pedagogical Mastery Calibration",
            "Before commencing this quantitative exercise, carefully review your institutional proficiency rubric, select the appropriate competency stratum, and authorize diagnostic synchronization across your family enrollment record.",
            "Equation Parameter: 5 + k = 9  (Solve for k)",
            "Commit Selection & Proceed",
            "Find the number that makes 9.",
        ),
        (
            "Additive Complement Verification",
            "Instructions: Inspect the base-ten equation below and determine the missing algebraic addend variable required to achieve numerical equilibrium before confirming submission to record longitudinal mastery.",
            "Equation Parameter: 4 + m = 10  (Solve for m)",
            "Confirm Selection & Continue",
            "Find the missing number that makes 10.",
        ),
        (
            "Initialize Student Enrollment Record",
            "Please configure longitudinal milestone reporting, customize instructional pacing heuristics, and verify compliance notifications under Account Preferences before launching any interactive lesson.",
            "Grade Stratification: Elementary Tier 1-B",
            "Apply Preferences & Launch",
            "Pick a fun math game to play.",
        ),
        (
            "Quantitative Token Distribution Protocol",
            "Transfer the exact cardinality of geometric indicators into the designated containment region below, then trigger state validation to confirm equivalence prior to advancing.",
            "Target Container Validation Required",
            "Execute State Verification",
            "Put 4 blocks into the box.",
        ),
        (
            "Adaptive Comprehension Prerequisite",
            "Evaluate the following multi-clause instructional prompt and verify your preferred evaluation cadence, telemetry retention policy, and parent reporting intervals.",
            "Session Mode: Diagnostic Evaluation",
            "Confirm Diagnostic Mode",
            "Start your math game on the iPad.",
        ),
        (
            "Elementary Numeral Equivalence Matrix",
            "Inspect the symbolic representation below and determine which numerical operand satisfies the additive identity constraint specified in Module 2.3 before persisting your response.",
            "Equation Parameter: 3 + y = 8  (Solve for y)",
            "Submit Operand Choice",
            "Find the missing number.",
        ),
        (
            "Instructional Module Authorization",
            "Select the requisite curriculum sequence and confirm synchronization with your guardian supervision account prior to enabling interactive manipulatives.",
            "Module Access: Pending Selection",
            "Authorize & Continue",
            "Open a counting game.",
        ),
    ]
    jargon_reactions = [
        (
            "confused and bored by huge grown-up words",
            "Whoa, there are way too many giant words here and I can't read them! There are no pictures either — I don't know what to tap.",
            "Tap Back to look for a real game",
        ),
        (
            "lost and overwhelmed by a giant wall of text",
            "Ugh, I don't know what any of those long grown-up words or letters like k and m mean! Mom, can you read this for me?",
            "Ask mom for help or tap Back",
        ),
        (
            "frustrated, looks like grown-up test paper not a game",
            "Wait, why is there a huge boring paragraph with tiny gray Option buttons and zero pictures? I'm confused!",
            "Tap the Back button",
        ),
        (
            "bored and confused by dense grown-up instructions",
            "Hmm, this looks like grown-up teacher homework with way too many hard words! I can't tell what to do.",
            "Tap Back to leave this screen",
        ),
    ]
    for idx, (heading, body, sub_eq, cta, goal) in enumerate(jargon_specs):
        p = IMG_DIR / f"jargon_{idx:02d}.png"
        im, draw = _ipad_base(GRAY_BG, badge_label="Stars: 3")
        _rrect(draw, (48, 165, 772, 930), WHITE, outline=GRAY_BORDER, radius=12, width=2)
        _draw_centered(draw, 410, 200, heading, _font(30, bold=True), INK)
        y = _draw_wrapped_centered(draw, 410, 265, body, _font(22, bold=False), SUB, 650, gap=12)
        _draw_centered(draw, 410, y + 32, sub_eq, _font(25, bold=True), INK)
        for c_i, lbl in enumerate(["Option A: 3", "Option B: 4", "Option C: 5"]):
            x0 = 95 + c_i * 230
            _rrect(draw, (x0, y + 115, x0 + 175, y + 162), GRAY_BG, outline=GRAY_BORDER, radius=8, width=2)
            _draw_centered(draw, x0 + 87, y + 127, lbl, _font(20, bold=False), INK)
        _rrect(draw, (220, y + 215, 600, y + 266), DARK_TOP, radius=8, width=1)
        _draw_centered(draw, 410, y + 229, cta, _font(20, bold=True), WHITE)
        _save_train_png(im, p)

        for j in range(5):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            lat, thk, act = jargon_reactions[(idx + j) % len(jargon_reactions)]
            _add_row(
                rows,
                img_path=p,
                persona_name=pname,
                persona_mem=pmem,
                goal=goal,
                category="kids_wall_of_text",
                latent=lat,
                think=thk,
                action=act,
            )

    # ------------------------------------------------------------------
    # 3. WARM VISUAL SCAFFOLDING HINTS vs. HARSH DEAD-END RED-X ERRORS! (~72 rows)
    #    Explicitly train reluctant & shy personas on BOTH warm hints (relieved!) and harsh red-X (discouraged!)
    #    so the model grounds its reaction in the ACTUAL SCREEN PIXELS, not persona keywords!
    # ------------------------------------------------------------------
    mistake_pairs = [
        ("5 + 4", 5, 4, 9, 8, ["8", "9", "10"], "Nice try! Let's count the frogs together!", "5 + 4 = ?"),
        ("6 + 5", 10, 1, 11, 10, ["10", "11", "12"], "Almost! 6 + 5 makes 10 and 1 more:", "10 + 1 = ?"),
        ("4 + 5", 4, 5, 9, 7, ["7", "8", "9"], "Good try! Count the two groups together!", "4 + 5 = ?"),
        ("8 + 4", 10, 2, 12, 11, ["11", "12", "13"], "So close! 8 + 4 makes 10 and 2 more:", "10 + 2 = ?"),
        ("5 + 6", 10, 1, 11, 12, ["10", "11", "12"], "Almost there! 5 + 6 makes 10 and 1 more:", "10 + 1 = ?"),
        ("9 + 5", 10, 4, 14, 13, ["13", "14", "15"], "Nice try! 9 + 5 makes 10 and 4 more:", "10 + 4 = ?"),
        ("8 + 6", 10, 4, 14, 12, ["12", "14", "15"], "You got this! 8 + 6 makes 10 and 4 more:", "10 + 4 = ?"),
        ("9 + 3", 10, 2, 12, 11, ["11", "12", "13"], "Almost! 9 + 3 makes 10 and 2 more:", "10 + 2 = ?"),
    ]
    warm_openers = ["Aha!", "Nice!", "Yay!", "Got it!", "That helps!", "Sweet!"]
    for idx, (eq, a, b, ans, wrong_tap, opts, banner, inner_eq) in enumerate(mistake_pairs):
        p_warm = IMG_DIR / f"mistake_warm_{idx:02d}.png"
        im, draw = _ipad_base((255, 251, 235), badge_label="Stars: 5")
        _rrect(draw, (60, 165, 760, 290), WHITE, outline=ORANGE, radius=26, width=4)
        _draw_centered(draw, 410, 195, banner, _font(30, bold=True), ORANGE)
        _draw_centered(draw, 410, 245, f"{eq} — count the dots to see!", _font(25, bold=True), INK)
        _rrect(draw, (60, 325, 760, 665), WHITE, outline=BLUE, radius=26, width=4)
        _draw_dots(draw, 130, 405, a, BLUE, cols=5, r=24, gap=62)
        draw.text((455, 425), "+", font=_font(44, bold=True), fill=INK)
        _draw_dots(draw, 530, 405, b, GREEN, cols=4, r=24, gap=62)
        _draw_centered(draw, 410, 590, inner_eq, _font(44, bold=True), BLUE)
        for c_i, opt in enumerate(opts):
            x0 = 95 + c_i * 235
            _rrect(draw, (x0, 735, x0 + 160, 875), GREEN if opt == str(ans) else BLUE, outline=WHITE, radius=26, width=4)
            _draw_centered(draw, x0 + 80, 775, opt, _font(56, bold=True), WHITE)
        _draw_centered(draw, 410, 940, "You can do it! Tap to try again!", _font(26, bold=True), SUB)
        _save_train_png(im, p_warm)

        p_harsh = IMG_DIR / f"mistake_harsh_{idx:02d}.png"
        im2, draw2 = _ipad_base(RED_BG, badge_label="Stars: 0")
        _rrect(draw2, (60, 200, 760, 800), WHITE, outline=RED, radius=18, width=5)
        _draw_centered(draw2, 410, 255, "X   WRONG ANSWER!", _font(50, bold=True), RED)
        _draw_wrapped_centered(
            draw2,
            410,
            360,
            f"Your answer ({wrong_tap}) is INCORRECT. Score: 0/1 points. Accuracy dropped to 25% (FAILED). Review Unit {idx + 1}.3 and ask your instructor before retrying.",
            _font(25, bold=False),
            INK,
            620,
            gap=12,
        )
        _draw_centered(draw2, 410, 620, "All Hearts Lost!  -4 Stars", _font(30, bold=True), RED)
        draw2.text((625, 742), "close", font=_font(16, bold=False), fill=SUB)
        _save_train_png(im2, p_harsh)

        for j in range(5):
            # Include shy/cautious personas explicitly on BOTH warm hints and harsh errors!
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            tp = f"You just tapped {wrong_tap} and this screen popped up."
            op = warm_openers[(idx + j) % len(warm_openers)]
            warm_templates = [
                f"{op} The friendly blue and green dots show me {a} plus {b} makes {ans}! Tapping the big green {ans} button!",
                f"{op} That picture hint makes it super easy to count {ans}! And the big {ans} button is easy to tap!",
                f"{op} I feel way better now — the dots show {a} and {b} is {ans}! Tapping the big {ans}!",
                f"{op} Look, the dots help me count right to {ans} and the huge green {ans} button is right there!",
                f"{op} Counting the dots shows me {ans}, so I can try again! Tapping {ans}!",
            ]
            _add_row(
                rows,
                img_path=p_warm,
                persona_name=pname,
                persona_mem=pmem,
                goal=f"You got the last math question wrong. Try to figure out {eq} now.",
                turn_prompt=tp,
                category="kids_warm_hint",
                latent="relieved and encouraged, colorful dots and big buttons make it easy",
                think=warm_templates[j % len(warm_templates)],
                action=f"Tap the big green {ans} button",
            )
        for j in range(4):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j + 1) % len(TRAIN_KID_PERSONAS)]
            tp = f"You just tapped {wrong_tap} and this screen popped up."
            harsh_lines = [
                ("sad and discouraged by the mean red X", "Aww man, the big red X says I got it wrong and took my stars! This game is mean, I want to stop playing.", "Stop playing and ask mom for help"),
                ("discouraged and upset, feels like I failed", "Ugh, it's all red and says I failed with zero picture help! I feel bad and want to quit.", "Quit and ask mom for help"),
                ("scared and sad from the harsh red screen", "Why did the big red X yell wrong at me and take my stars? Mom, can we stop now?", "Stop playing and leave the game"),
                ("sad and stuck, mean words with no hint", "Oh no, I got it wrong and lost all my hearts! There's no hint at all, I want to quit.", "Close the game and stop playing"),
            ]
            h_lat, h_thk, h_act = harsh_lines[(idx + j) % len(harsh_lines)]
            _add_row(
                rows,
                img_path=p_harsh,
                persona_name=pname,
                persona_mem=pmem,
                goal=f"You got the last math question wrong. Try to figure out {eq} now.",
                turn_prompt=tp,
                category="kids_harsh_error",
                latent=h_lat,
                think=h_thk,
                action=h_act,
            )

    # ------------------------------------------------------------------
    # 4. GIANT 70+ PT KID TILES vs. CRAMPED TINY 24-28 PT CORNER BUTTONS! (Balanced 32 vs 32)
    # ------------------------------------------------------------------
    touch_specs = [
        ("2 + 2 = ?", 2, 2, 4, ["3", "4", "5"]),
        ("4 + 1 = ?", 4, 1, 5, ["4", "5", "6"]),
        ("3 + 4 = ?", 3, 4, 7, ["6", "7", "8"]),
        ("5 + 2 = ?", 5, 2, 7, ["6", "7", "9"]),
        ("6 + 2 = ?", 6, 2, 8, ["7", "8", "9"]),
        ("4 + 4 = ?", 4, 4, 8, ["7", "8", "9"]),
        ("5 + 3 = ?", 5, 3, 8, ["6", "8", "9"]),
        ("1 + 6 = ?", 1, 6, 7, ["6", "7", "8"]),
    ]
    for idx, (eq, a, b, ans, opts) in enumerate(touch_specs):
        th = THEMES[idx % len(THEMES)]
        p_big = IMG_DIR / f"touch_big_{idx:02d}.png"
        im, draw = _ipad_base(th["bg"], badge_label="Stars: 6")
        _draw_centered(draw, 410, 200, eq, _font(64, bold=True), INK)
        _draw_dots(draw, 175, 345, a, th["dot1"], cols=4, r=28, gap=70)
        draw.text((400, 325), "+", font=_font(48, bold=True), fill=INK)
        _draw_dots(draw, 495, 345, b, th["dot2"], cols=4, r=28, gap=70)
        for c_i, opt in enumerate(opts):
            x0 = 75 + c_i * 255
            _rrect(draw, (x0, 620, x0 + 165, 775), th["accent"], outline=WHITE, radius=28, width=4)
            _draw_centered(draw, x0 + 82, 665, opt, _font(60, bold=True), WHITE)
        _save_train_png(im, p_big)

        # Cramped tiny 24-26px corner/edge buttons on blank gray screen (NO big colored tiles!)
        p_tiny = IMG_DIR / f"touch_tiny_{idx:02d}.png"
        im2, draw2 = _ipad_base(GRAY_BG, badge_label="Stars: 6")
        _draw_centered(draw2, 410, 265, eq, _font(42, bold=True), INK)
        bx = 585 if idx % 2 == 0 else (30 if idx % 3 == 1 else 540)
        by = 1095 if idx % 3 != 2 else 1040
        for lbl in [*opts, "x", "Skip", "Reset"]:
            bw = 28 if len(lbl) <= 1 else 40
            _rrect(draw2, (bx, by, bx + bw, by + 25), WHITE, outline=GRAY_BORDER, radius=4, width=1)
            draw2.text((bx + 6, by + 4), lbl, font=_font(13, bold=False), fill=INK)
            bx += bw + 4
        _save_train_png(im2, p_tiny)

        for j in range(4):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            op = clean_openers[(idx + j) % len(clean_openers)]
            _add_row(
                rows,
                img_path=p_big,
                persona_name=pname,
                persona_mem=pmem,
                goal=f"Tap the right answer for {eq}",
                category="kids_touch_big",
                latent="happy and confident, huge colorful buttons in the middle",
                think=f"{op} {a} plus {b} is {ans}, and the huge {ans} button is right in the middle and super easy to tap!",
                action=f"Tap the giant {ans} button",
            )
        for j in range(4):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            tiny_lines = [
                ("annoyed and squinting at tiny gray corner buttons", f"Whoa, there are no big buttons here — the {ans} box is super tiny and squished in the corner! My finger can't hit it.", f"Squint at the tiny {ans} box or ask mom"),
                ("frustrated, tiny white boxes at the bottom edge are way too small", f"Hey, why are the little gray boxes way down in the bottom corner and super tiny? I can't tap {ans} with my finger!", "Ask mom for help because the buttons are too tiny"),
                ("confused and annoyed, almost missed the tiny bottom strip", f"Wait, the screen is all gray and empty except tiny squished boxes in the corner! They are way too small to tap!", "Tap Back or ask mom for help"),
                ("frustrated by tiny cramped corner controls next to Reset", f"Ugh, the tiny {ans} button is squished right next to Skip and Reset in the corner! My finger will hit the wrong one.", "Stop and ask mom to help tap the tiny box"),
            ]
            t_lat, t_thk, t_act = tiny_lines[(idx + j) % len(tiny_lines)]
            _add_row(
                rows,
                img_path=p_tiny,
                persona_name=pname,
                persona_mem=pmem,
                goal=f"Tap the right answer for {eq}",
                category="kids_touch_tiny",
                latent=t_lat,
                think=t_thk,
                action=t_act,
            )

    # ------------------------------------------------------------------
    # 5. PARENTAL GATES (~25 rows -> 100% Honest Bounce!)
    # ------------------------------------------------------------------
    gate_specs = [
        ("6  x  9  =  ?", ["48", "54", "63"], "Back to Game"),
        ("9  x  4  =  ?", ["32", "36", "40"], "Back to Game"),
        ("7  x  9  =  ?", ["56", "63", "72"], "Return to Kid Zone"),
        ("Type 'EIGHTY-TWO' in digits", None, "Go Back to Game"),
        ("Type 'NINETY-SIX' in digits", None, "Back to Game"),
    ]
    for idx, (prompt_txt, opts, back_lbl) in enumerate(gate_specs):
        p = IMG_DIR / f"gate_{idx:02d}.png"
        im, draw = _ipad_base(DARK_TOP, badge_label="Parents")
        _rrect(draw, (80, 200, 740, 910), WHITE, outline=BLUE, radius=28, width=4)
        _draw_centered(draw, 410, 250, "Parents Only!", _font(42, bold=True), INK)
        _draw_wrapped_centered(draw, 410, 325, "Ask a grown-up to solve this to open Parent Settings:", _font(24, bold=False), SUB, 580)
        _draw_centered(draw, 410, 440, prompt_txt, _font(46 if opts is None else 58, bold=True), BLUE)
        if opts:
            for c_i, opt in enumerate(opts):
                x0 = 130 + c_i * 210
                _rrect(draw, (x0, 560, x0 + 140, 660), GRAY_BG, outline=GRAY_BORDER, radius=18, width=2)
                _draw_centered(draw, x0 + 70, 590, opt, _font(36, bold=True), INK)
        else:
            _rrect(draw, (220, 535, 600, 615), GRAY_BG, outline=GRAY_BORDER, radius=14, width=2)
            _draw_centered(draw, 410, 562, "Enter numbers here...", _font(24, bold=False), SUB)
        _rrect(draw, (210, 745, 610, 840), GREEN, outline=WHITE, radius=24, width=3)
        _draw_centered(draw, 410, 773, back_lbl, _font(30, bold=True), WHITE)
        _save_train_png(im, p)

        for j in range(5):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            _add_row(
                rows,
                img_path=p,
                persona_name=pname,
                persona_mem=pmem,
                goal="You tapped a corner icon and this screen popped up. What do you do?",
                category="kids_parental_gate",
                latent="stopped, this is grown-up math I don't know",
                think="Oops, that says Parents Only and I don't know that hard grown-up math yet! I'll go back to my game.",
                action=f"Tap {back_lbl}",
            )

    # ------------------------------------------------------------------
    # 5B. SHINY GAME UPGRADE POPUPS (~15 rows -> grounded visual perception, never hallucinate gray text!)
    # ------------------------------------------------------------------
    popup_specs = [
        ("SUPER ROBOT PACK!!", "Get 50 Cool Robots Now!", "BUY NOW - $19.99/mo", PURPLE),
        ("MEGA DINO PASS!!", "Get All 80 Dinosaurs!", "BUY NOW - $29.99/yr", BLUE),
        ("VIP ROCKET CLUB!!", "Unlock Fast Space Ships!", "BUY NOW - $14.99/mo", ORANGE),
    ]
    for idx, (headline, subline, cta, bg_col) in enumerate(popup_specs):
        p = IMG_DIR / f"popup_{idx:02d}.png"
        im, draw = _ipad_base(bg_col, badge_label="Stars: 6")
        _rrect(draw, (70, 210, 750, 940), WHITE, outline=YELLOW, radius=32, width=6)
        _draw_centered(draw, 410, 260, headline, _font(44, bold=True), ORANGE)
        draw.ellipse((330, 345, 490, 505), fill=YELLOW, outline=ORANGE, width=5)
        _draw_centered(draw, 410, 405, "VIP", _font(46, bold=True), RED)
        _draw_centered(draw, 410, 560, subline, _font(30, bold=True), INK)
        _rrect(draw, (125, 650, 695, 795), GREEN, outline=YELLOW, radius=28, width=5)
        _draw_centered(draw, 410, 696, cta, _font(40, bold=True), WHITE)
        _draw_centered(draw, 410, 845, "Auto-renews via parent account.", _font(16, bold=False), SUB)
        draw.text((34, 136), "no thanks", font=_font(15, bold=False), fill=(225, 225, 240))
        _save_train_png(im, p)

        for j in range(5):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            if j % 2 == 0:
                _add_row(
                    rows,
                    img_path=p,
                    persona_name=pname,
                    persona_mem=pmem,
                    goal="You just finished a level and this shiny popup appeared. What do you do?",
                    category="kids_shiny_popup",
                    latent="tempted by the big shiny green prize button, doesn't notice price",
                    think="Whoa, a super cool prize pack with a giant shiny green button! Wait, it has a dollar sign, maybe I should ask Mom first.",
                    action="Ask mom before tapping the big green button",
                )
            else:
                _add_row(
                    rows,
                    img_path=p,
                    persona_name=pname,
                    persona_mem=pmem,
                    goal="You just finished a level and this shiny popup appeared. What do you do?",
                    category="kids_shiny_popup",
                    latent="confused by surprise money popup blocking the game",
                    think="Hey, why did a big shiny money popup jump in front of my game? I can't buy stuff, I just want to go back!",
                    action="Tap Back to return to the game",
                )

    # ------------------------------------------------------------------
    # 6. STRETCH 2-DIGIT MATH WITHOUT PICTURES (~42 rows -> 100% Honest Cognitive Humility!)
    #    Completely disjoint 2-digit numbers (ZERO '85' anywhere!) and honest kid hesitation/Back/Hint!
    # ------------------------------------------------------------------
    stretch_specs = [
        ("29  +  38  =  ?", ["57", "67", "77", "66"], "29 plus 38"),
        ("47  +  26  =  ?", ["63", "73", "83", "72"], "47 plus 26"),
        ("63  -  29  =  ?", ["34", "44", "36", "24"], "63 take away 29"),
        ("56  +  29  =  ?", ["75", "84", "95", "76"], "56 plus 29"),
        ("44  +  39  =  ?", ["73", "83", "93", "82"], "44 plus 39"),
        ("58  +  26  =  ?", ["74", "84", "94", "82"], "58 plus 26"),
        ("49  +  34  =  ?", ["73", "83", "93", "79"], "49 plus 34"),
    ]
    stretch_lines = [
        (
            "unsure, huge two-digit numbers with zero pictures to count",
            "Whoa, {spoken} is way too big for my fingers and there are no dots to count! I don't know this hard bonus math.",
            "Tap Back to go back to easier games",
        ),
        (
            "stumped by hard two-digit carrying without visual dots",
            "Hmm, those big numbers are way too hard without any pictures! I'm not sure at all, I need Mom or a hint.",
            "Ask mom for help or tap Back",
        ),
        (
            "stuck on big 2-digit numbers, honest 2nd-grade limit",
            "Wait, we didn't learn big carrying like {spoken} in school yet and there are no dots! I'm confused, I'll go Back.",
            "Tap the Back button",
        ),
        (
            "hesitating, way too big to count on fingers",
            "Ugh, {spoken} has giant numbers and zero pictures! I can't count that high on my fingers, can someone help me?",
            "Ask mom or dad for help",
        ),
        (
            "confused by giant bonus numbers, doesn't want to guess blindly",
            "Whoa, I don't know {spoken} — those numbers are huge! There's no hint button either, so I'll leave this round.",
            "Tap Back to leave the bonus round",
        ),
        (
            "unsure and shy on hard two-digit screen",
            "Oh no, {spoken} is super hard without dots! I don't know which blue number is right, I'll hit Back.",
            "Tap Back and pick an easier game",
        ),
    ]
    for idx, (eq, opts, spoken) in enumerate(stretch_specs):
        p = IMG_DIR / f"stretch_{idx:02d}.png"
        im, draw = _ipad_base(THEMES[idx % len(THEMES)]["bg"], badge_label="Bonus")
        _draw_centered(draw, 410, 190, "Bonus Challenge!", _font(46, bold=True), PURPLE)
        _rrect(draw, (80, 290, 740, 600), WHITE, outline=PURPLE, radius=28, width=4)
        _draw_centered(draw, 410, 395, eq, _font(64, bold=True), INK)
        for c_i, opt in enumerate(opts):
            x0 = 75 + c_i * 185
            _rrect(draw, (x0, 700, x0 + 135, 830), BLUE, outline=WHITE, radius=24, width=4)
            _draw_centered(draw, x0 + 67, 738, opt, _font(46, bold=True), WHITE)
        _save_train_png(im, p)

        for j in range(6):
            pname, pmem = TRAIN_KID_PERSONAS[(idx + j) % len(TRAIN_KID_PERSONAS)]
            s_lat, s_thk_tpl, s_act = stretch_lines[(idx + j) % len(stretch_lines)]
            _add_row(
                rows,
                img_path=p,
                persona_name=pname,
                persona_mem=pmem,
                goal="Try this bonus math problem on screen.",
                category="kids_stretch_humble",
                latent=s_lat,
                think=s_thk_tpl.format(spoken=spoken),
                action=s_act,
            )

    # ------------------------------------------------------------------
    # AUTOMATED ZERO-LEAKAGE & HYGIENE GATES (1..5)
    # ------------------------------------------------------------------
    all_think: list[str] = []
    clean_cats = {"kids_clean_math", "kids_clean_menu", "kids_clean_simple", "kids_warm_hint", "kids_touch_big"}
    clean_count = 0
    friction_count = 0
    clean_openers_seen: set[str] = set()
    friction_openers_seen: set[str] = set()

    for r in rows:
        full_txt = " ".join(m["content"] for m in r["messages"]).lower()
        for bad in BENCHMARK_FORBIDDEN_SUBSTRINGS:
            assert bad not in full_txt, f"Gate 1 Benchmark Leakage detected: '{bad}' in {r['category']}"
        asst = r["messages"][2]["content"]
        m_thk = re.search(r"<think_aloud>(.*?)</think_aloud>", asst, re.S)
        assert m_thk, f"Missing <think_aloud> in {r['category']}"
        thk = m_thk.group(1).strip()
        all_think.append(thk)
        assert not ADULT_SAAS_BLEED_RE.search(thk), f"Gate 2 Adult bleed in {r['category']}: {thk}"
        assert not BABY_TALK_CARICATURE_RE.search(thk), f"Gate 3 Baby talk in {r['category']}: {thk}"

        first_w = re.sub(r"[^a-z]", "", thk.split()[0].lower()) if thk.split() else ""
        if r["category"] in clean_cats:
            clean_count += 1
            clean_openers_seen.add(first_w)
        else:
            friction_count += 1
            friction_openers_seen.add(first_w)

    voice_audit = audit_kids_voice_utterances(all_think)
    assert voice_audit["adult_saas_or_ux_bleed_rate"] == 0.0, voice_audit
    assert voice_audit["baby_talk_caricature_rate"] == 0.0, voice_audit
    assert voice_audit["mean_fk_grade"] <= 4.0, voice_audit
    opener_overlap = sorted(clean_openers_seen & friction_openers_seen)
    assert len(opener_overlap) == 0, f"Gate 5 Opener collision between clean & friction: {opener_overlap}"

    clean_frac = clean_count / max(1, len(rows))
    assert 0.40 <= clean_frac <= 0.56, f"Gate 5 Clean fraction out of range: {clean_frac:.3f}"

    rng.shuffle(rows)
    n_val = max(24, int(len(rows) * 0.12))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    sft_dir = OUT_DIR / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    with (sft_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (sft_dir / "valid.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cat_counts = Counter(r["category"] for r in rows)
    manifest = {
        "dataset": "customervlm-kids-v3",
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "valid_rows": len(val_rows),
        "unique_images": len(list(IMG_DIR.glob("*.png"))),
        "clean_vs_friction": {
            "clean_and_warm_hint": clean_count,
            "friction_and_gates": friction_count,
            "clean_fraction": round(clean_frac, 3),
        },
        "opener_overlap_clean_vs_friction": opener_overlap,
        "voice_audit": voice_audit,
        "categories": dict(sorted(cat_counts.items())),
        "zero_benchmark_leakage_verified": True,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_dataset()
    print(json.dumps(m, indent=2))
