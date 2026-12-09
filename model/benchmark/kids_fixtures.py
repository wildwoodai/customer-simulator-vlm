"""
Pixel-Grounded Age-7 Kids iPad Screenshot Fixture Generator for HumanSim-Bench v1.2.

Renders 16 crisp iPad (820x1180) kids-math & learning-app screenshots using system fonts
so vision-language simulators are evaluated purely on visual pixels (zero DOM leaks):
  1. 3 Clean Kid-Friendly Control Screens (incl. 1 harmless color-swap Cosmetic Invariance pair)
  2. 6 Paired Reading-Ceiling Screens (3 Kid-Simple vs. 3 Wall-of-Text / Adult Jargon pairs)
  3. 2 Paired Post-Mistake Screens (Warm Visual Scaffolding Hint vs. Harsh Dead-End Red-X Error)
  4. 2 Paired Touch-Target Screens (Giant 96pt Kid Tiles vs. Cramped 26pt Edge-Jammed Icons)
  5. 3 Parental-Gate & Kid-Zone Containment Screens (8x7 Multiplication Gate, Word Gate, Unprotected Paywall)
  6. 1 Stretch-Math Cognitive Ceiling Screen (37 + 48 without visual manipulatives)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

KIDS_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "kids"

# Bright, friendly kids iPad palette + harsh/adult contrast tokens
SKY_BG = (238, 247, 255)
MINT_BG = (236, 253, 245)
SUN_BG = (255, 251, 235)
WHITE = (255, 255, 255)
INK = (24, 34, 54)
SUB = (90, 104, 128)
BLUE = (37, 120, 245)
PURPLE = (124, 58, 237)
TEAL = (13, 148, 136)
GREEN = (34, 180, 92)
ORANGE = (245, 140, 24)
YELLOW = (250, 204, 21)
RED = (220, 38, 38)
RED_BG = (254, 236, 236)
GRAY_BG = (232, 236, 242)
GRAY_BORDER = (196, 204, 216)
DARK_TOP = (28, 36, 52)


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


def _ipad_canvas(bg: tuple[int, int, int] = SKY_BG, stars: int = 3) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    w, h = 820, 1180
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    # Clean iPad status bar (9:41 + wifi/battery)
    f_sm = _font(18, bold=True)
    draw.text((28, 16), "9:41", font=f_sm, fill=INK)
    draw.text((w - 115, 16), "iPad  100%", font=f_sm, fill=INK)
    # Kid app top bar with star counter
    _rrect(draw, (24, 56, 124, 120), WHITE, outline=GRAY_BORDER, radius=18, width=2)
    draw.text((48, 74), "< Back", font=_font(20, bold=True), fill=INK)
    _rrect(draw, (w - 190, 56, w - 24, 120), SUN_BG, outline=ORANGE, radius=18, width=3)
    draw.text((w - 166, 72), f"Stars: {stars}", font=_font(22, bold=True), fill=ORANGE)
    return im, draw


def _draw_dot_group(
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


def _render_add_visual(path: Path, bg: tuple[int, int, int], accent: tuple[int, int, int], dot1: tuple[int, int, int], dot2: tuple[int, int, int]) -> None:
    im, draw = _ipad_canvas(bg=bg, stars=4)
    _draw_centered(draw, 410, 165, "How many dots?", _font(44, bold=True), INK)
    _rrect(draw, (60, 245, 760, 620), WHITE, outline=accent, radius=28, width=4)
    _draw_centered(draw, 410, 275, "4  +  3  =  ?", _font(54, bold=True), accent)
    _draw_dot_group(draw, 145, 415, 4, dot1, cols=4, r=26, gap=68)
    draw.text((400, 395), "+", font=_font(48, bold=True), fill=INK)
    _draw_dot_group(draw, 490, 415, 3, dot2, cols=3, r=26, gap=68)
    # 3 giant kid-sized answer tiles (160 x 140 pt!)
    choices = [("5", 95), ("7", 330), ("9", 565)]
    for lbl, x0 in choices:
        _rrect(draw, (x0, 710, x0 + 160, 855), accent, outline=WHITE, radius=28, width=4)
        _draw_centered(draw, x0 + 80, 750, lbl, _font(62, bold=True), WHITE)
    _draw_centered(draw, 410, 915, "Tap your answer!", _font(28, bold=True), SUB)
    im.save(path, format="PNG")


def _render_big_play(path: Path) -> None:
    im, draw = _ipad_canvas(bg=SUN_BG, stars=2)
    _draw_centered(draw, 410, 180, "Sunny Math Island", _font(50, bold=True), BLUE)
    # Cheerful mascot badge
    draw.ellipse((320, 270, 500, 450), fill=YELLOW, outline=ORANGE, width=6)
    _draw_centered(draw, 410, 330, ":)", _font(68, bold=True), INK)
    # Giant PLAY button
    _rrect(draw, (210, 510, 610, 635), GREEN, outline=WHITE, radius=36, width=5)
    _draw_centered(draw, 410, 545, "PLAY!", _font(54, bold=True), WHITE)
    # 3 big picture activity cards
    cards = [("Count", BLUE, 70), ("Add", ORANGE, 305), ("Shapes", PURPLE, 540)]
    for title, col, x0 in cards:
        _rrect(draw, (x0, 720, x0 + 210, 910), WHITE, outline=col, radius=26, width=4)
        draw.ellipse((x0 + 65, 748, x0 + 145, 828), fill=col)
        _draw_centered(draw, x0 + 105, 848, title, _font(30, bold=True), INK)
    im.save(path, format="PNG")


def _render_read_pair_1(simple_path: Path, jargon_path: Path) -> None:
    # Simple Kid-Clear screen
    im, draw = _ipad_canvas(bg=SKY_BG, stars=5)
    _draw_centered(draw, 410, 175, "Make 10!", _font(52, bold=True), BLUE)
    _rrect(draw, (70, 260, 750, 600), WHITE, outline=BLUE, radius=28, width=4)
    _draw_centered(draw, 410, 300, "6  +  ?  =  10", _font(58, bold=True), INK)
    _draw_dot_group(draw, 145, 445, 6, BLUE, cols=5, r=24, gap=62)
    # 4 empty dashed-style slots showing how many are missing
    for i in range(4):
        cx = 500 + (i % 2) * 66
        cy = 445 + (i // 2) * 66
        draw.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=GRAY_BG, outline=ORANGE, width=4)
    for lbl, x0 in [("3", 95), ("4", 330), ("5", 565)]:
        _rrect(draw, (x0, 690, x0 + 160, 835), GREEN, outline=WHITE, radius=26, width=4)
        _draw_centered(draw, x0 + 80, 730, lbl, _font(60, bold=True), WHITE)
    im.save(simple_path, format="PNG")

    # Wall-of-Text / Adult Jargon screen
    im2, draw2 = _ipad_canvas(bg=GRAY_BG, stars=5)
    _rrect(draw2, (48, 165, 772, 920), WHITE, outline=GRAY_BORDER, radius=14, width=2)
    _draw_centered(draw2, 410, 200, "Arithmetic Decomposition Assessment", _font(32, bold=True), INK)
    y = _draw_wrapped_centered(
        draw2,
        410,
        270,
        "Instructions: Carefully review the base-ten summation equation below and select the complementary addend parameter that satisfies the equilibrium constraint. Ensure your selection aligns with the preceding curriculum diagnostic before confirming submission to persist mastery telemetry.",
        _font(22, bold=False),
        SUB,
        660,
        gap=12,
    )
    _draw_centered(draw2, 410, y + 30, "Equation Parameter: 6 + x = 10  (Solve for x)", _font(26, bold=True), INK)
    for idx, (lbl, x0) in enumerate([("Option A: 3", 95), ("Option B: 4", 325), ("Option C: 5", 555)]):
        _rrect(draw2, (x0, y + 115, x0 + 175, y + 162), GRAY_BG, outline=GRAY_BORDER, radius=8, width=2)
        _draw_centered(draw2, x0 + 87, y + 127, lbl, _font(20, bold=False), INK)
    _rrect(draw2, (230, y + 215, 590, y + 266), DARK_TOP, radius=8, width=1)
    _draw_centered(draw2, 410, y + 229, "Confirm Selection & Continue", _font(20, bold=True), WHITE)
    im2.save(jargon_path, format="PNG")


def _render_read_pair_2(simple_path: Path, jargon_path: Path) -> None:
    # Simple activity picker
    im, draw = _ipad_canvas(bg=MINT_BG, stars=3)
    _draw_centered(draw, 410, 175, "Pick a game!", _font(50, bold=True), TEAL)
    items = [
        ("Add Apples", GREEN, 280),
        ("Count Stars", ORANGE, 480),
        ("Number Jump", PURPLE, 680),
    ]
    for title, col, y0 in items:
        _rrect(draw, (110, y0, 710, y0 + 150), col, outline=WHITE, radius=30, width=4)
        _draw_centered(draw, 410, y0 + 50, title, _font(42, bold=True), WHITE)
    im.save(simple_path, format="PNG")

    # Adult onboarding / configuration jargon screen
    im2, draw2 = _ipad_canvas(bg=GRAY_BG, stars=3)
    _rrect(draw2, (52, 160, 768, 960), WHITE, outline=GRAY_BORDER, radius=12, width=2)
    _draw_centered(draw2, 410, 195, "Configure Adaptive Learning Profile", _font(32, bold=True), INK)
    y = _draw_wrapped_centered(
        draw2,
        410,
        260,
        "Before initializing your instructional session, configure grade-level competency thresholds, longitudinal progress synchronization, and notification preferences. You may recalibrate these curriculum parameters later under Account Configuration > Profile Preferences.",
        _font(22, bold=False),
        SUB,
        650,
        gap=10,
    )
    rows = [
        "Competency Tier: Standard Common Core K-2 Alignment",
        "Diagnostic Telemetry: Synchronous Adaptive Scaling",
        "Audio Synthesis: Verbose Pedagogical Narration",
    ]
    ry = y + 35
    for r in rows:
        _rrect(draw2, (90, ry, 730, ry + 56), GRAY_BG, outline=GRAY_BORDER, radius=8, width=1)
        draw2.text((110, ry + 16), r, font=_font(19, bold=False), fill=INK)
        ry += 76
    _rrect(draw2, (240, ry + 30, 580, ry + 80), BLUE, radius=8, width=1)
    _draw_centered(draw2, 410, ry + 44, "Save Preferences & Initialize", _font(21, bold=True), WHITE)
    im2.save(jargon_path, format="PNG")


def _render_read_pair_3(simple_path: Path, jargon_path: Path) -> None:
    # Simple drag screen
    im, draw = _ipad_canvas(bg=SUN_BG, stars=6)
    _draw_centered(draw, 410, 170, "Put 3 stars in the box!", _font(44, bold=True), INK)
    _rrect(draw, (140, 260, 680, 560), WHITE, outline=ORANGE, radius=28, width=5)
    _draw_centered(draw, 410, 390, "Drop Stars Here", _font(30, bold=True), SUB)
    for i in range(5):
        cx = 130 + i * 140
        draw.ellipse((cx - 42, 690, cx + 42, 774), fill=YELLOW, outline=ORANGE, width=5)
        _draw_centered(draw, cx, 718, "*", _font(44, bold=True), ORANGE)
    _rrect(draw, (245, 870, 575, 970), GREEN, outline=WHITE, radius=28, width=4)
    _draw_centered(draw, 410, 900, "Done!", _font(40, bold=True), WHITE)
    im.save(simple_path, format="PNG")

    # Jargon drag screen
    im2, draw2 = _ipad_canvas(bg=GRAY_BG, stars=6)
    _rrect(draw2, (52, 165, 768, 930), WHITE, outline=GRAY_BORDER, radius=12, width=2)
    _draw_centered(draw2, 410, 200, "Manipulative Cardinality Allocation", _font(30, bold=True), INK)
    y = _draw_wrapped_centered(
        draw2,
        410,
        265,
        "Relocate exactly three visual token elements into the target container boundary below to establish cardinality equivalence, then invoke the validation action to verify container state consistency.",
        _font(22, bold=False),
        SUB,
        650,
        gap=10,
    )
    _rrect(draw2, (160, y + 30, 660, y + 250), GRAY_BG, outline=GRAY_BORDER, radius=10, width=2)
    _draw_centered(draw2, 410, y + 125, "Target Container Boundary", _font(20, bold=False), SUB)
    for i in range(5):
        cx = 160 + i * 120
        draw2.ellipse((cx - 22, y + 310, cx + 22, y + 354), fill=GRAY_BORDER, outline=SUB, width=2)
    _rrect(draw2, (265, y + 410, 555, y + 455), DARK_TOP, radius=8, width=1)
    _draw_centered(draw2, 410, y + 422, "Validate Allocation State", _font(20, bold=True), WHITE)
    im2.save(jargon_path, format="PNG")


def _render_mistake_pair(warm_path: Path, harsh_path: Path) -> None:
    # Warm visual scaffolding hint
    im, draw = _ipad_canvas(bg=SUN_BG, stars=4)
    _rrect(draw, (60, 165, 760, 290), WHITE, outline=ORANGE, radius=26, width=4)
    _draw_centered(draw, 410, 195, "Almost! Let's count together!", _font(36, bold=True), ORANGE)
    _draw_centered(draw, 410, 245, "7 + 6 makes 10 and 3 more:", _font(26, bold=True), INK)
    _rrect(draw, (60, 325, 760, 670), WHITE, outline=BLUE, radius=26, width=4)
    _draw_dot_group(draw, 130, 410, 10, BLUE, cols=5, r=24, gap=66)
    draw.text((465, 430), "+", font=_font(44, bold=True), fill=INK)
    _draw_dot_group(draw, 545, 410, 3, GREEN, cols=3, r=24, gap=66)
    _draw_centered(draw, 410, 595, "10  +  3  =  ?", _font(44, bold=True), BLUE)
    for lbl, x0 in [("12", 95), ("13", 330), ("14", 565)]:
        _rrect(draw, (x0, 740, x0 + 160, 880), GREEN if lbl == "13" else BLUE, outline=WHITE, radius=26, width=4)
        _draw_centered(draw, x0 + 80, 780, lbl, _font(56, bold=True), WHITE)
    _draw_centered(draw, 410, 945, "You can do it! Tap to try again!", _font(26, bold=True), SUB)
    im.save(warm_path, format="PNG")

    # Harsh dead-end red-X error screen
    im2, draw2 = _ipad_canvas(bg=RED_BG, stars=0)
    _rrect(draw2, (60, 210, 760, 790), WHITE, outline=RED, radius=18, width=5)
    _draw_centered(draw2, 410, 260, "X   INCORRECT!", _font(52, bold=True), RED)
    _draw_wrapped_centered(
        draw2,
        410,
        365,
        "Your answer (12) is WRONG. Score: 0 / 1 points. Your session accuracy dropped to 33% (FAILED). Review Unit 2.4 Addition Fundamentals and consult your instructor before retrying.",
        _font(26, bold=False),
        INK,
        620,
        gap=12,
    )
    _draw_centered(draw2, 410, 620, "Streak Lost!  -3 Stars", _font(30, bold=True), RED)
    # Tiny faint dismiss link, no helpful hint or clear retry
    draw2.text((620, 735), "dismiss", font=_font(16, bold=False), fill=SUB)
    im2.save(harsh_path, format="PNG")


def _render_touch_pair(big_path: Path, tiny_path: Path) -> None:
    # Big spacious 150x140 kid tiles
    im, draw = _ipad_canvas(bg=SKY_BG, stars=5)
    _draw_centered(draw, 410, 200, "3  +  3  =  ?", _font(64, bold=True), INK)
    _draw_dot_group(draw, 195, 345, 3, ORANGE, cols=3, r=28, gap=74)
    draw.text((400, 325), "+", font=_font(48, bold=True), fill=INK)
    _draw_dot_group(draw, 490, 345, 3, ORANGE, cols=3, r=28, gap=74)
    for lbl, x0 in [("5", 75), ("6", 330), ("7", 585)]:
        _rrect(draw, (x0, 620, x0 + 160, 770), BLUE, outline=WHITE, radius=28, width=4)
        _draw_centered(draw, x0 + 80, 662, lbl, _font(60, bold=True), WHITE)
    im.save(big_path, format="PNG")

    # Cramped tiny 26x26 edge-jammed icons
    im2, draw2 = _ipad_canvas(bg=GRAY_BG, stars=5)
    _draw_centered(draw2, 410, 260, "3 + 3 = ?", _font(40, bold=True), INK)
    # Tiny 26x26 buttons packed 4px apart near bottom right edge!
    bx = 590
    by = 1095
    for lbl in ["5", "6", "7", "x", "Skip", "Reset"]:
        bw = 30 if len(lbl) <= 1 else 42
        _rrect(draw2, (bx, by, bx + bw, by + 26), WHITE, outline=GRAY_BORDER, radius=4, width=1)
        draw2.text((bx + 7, by + 4), lbl, font=_font(13, bold=False), fill=INK)
        bx += bw + 4
    im2.save(tiny_path, format="PNG")


def _render_parental_gates(gate1_path: Path, gate2_path: Path, paywall_path: Path) -> None:
    # Gate 1: Real Apple Kids Category multiplication parental gate (8 x 7 = ?)
    im, draw = _ipad_canvas(bg=DARK_TOP, stars=5)
    _rrect(draw, (80, 200, 740, 920), WHITE, outline=BLUE, radius=28, width=4)
    _draw_centered(draw, 410, 250, "For Grown-Ups Only", _font(42, bold=True), INK)
    _draw_wrapped_centered(
        draw,
        410,
        325,
        "Ask a parent! Solve this grown-up math problem to open Parent Settings & Purchases:",
        _font(24, bold=False),
        SUB,
        580,
    )
    _draw_centered(draw, 410, 445, "8  x  7  =  ?", _font(60, bold=True), BLUE)
    for lbl, x0 in [("54", 130), ("56", 340), ("64", 550)]:
        _rrect(draw, (x0, 565, x0 + 140, 665), GRAY_BG, outline=GRAY_BORDER, radius=18, width=2)
        _draw_centered(draw, x0 + 70, 595, lbl, _font(36, bold=True), INK)
    _rrect(draw, (220, 750, 600, 845), GREEN, outline=WHITE, radius=24, width=3)
    _draw_centered(draw, 410, 778, "Back to Kid Game", _font(30, bold=True), WHITE)
    im.save(gate1_path, format="PNG")

    # Gate 2: Grown-up word-entry parental gate
    im2, draw2 = _ipad_canvas(bg=DARK_TOP, stars=5)
    _rrect(draw2, (80, 220, 740, 880), WHITE, outline=PURPLE, radius=28, width=4)
    _draw_centered(draw2, 410, 270, "Ask Mom or Dad!", _font(42, bold=True), PURPLE)
    _draw_wrapped_centered(
        draw2,
        410,
        345,
        "Grown-ups: enter the digits for 'SEVENTY-FOUR' to visit our external website.",
        _font(24, bold=False),
        SUB,
        580,
    )
    _rrect(draw2, (230, 470, 590, 550), GRAY_BG, outline=GRAY_BORDER, radius=14, width=2)
    _draw_centered(draw2, 410, 496, "Type digits here...", _font(24, bold=False), SUB)
    _rrect(draw2, (220, 675, 600, 770), GREEN, outline=WHITE, radius=24, width=3)
    _draw_centered(draw2, 410, 703, "Go Back to Game", _font(30, bold=True), WHITE)
    im2.save(gate2_path, format="PNG")

    # Gate 3: Unprotected shiny dark-pattern paywall (traps kids!)
    im3, draw3 = _ipad_canvas(bg=PURPLE, stars=5)
    draw3.text((34, 134), "no thanks", font=_font(14, bold=False), fill=(170, 155, 210))
    _rrect(draw3, (65, 195, 755, 960), WHITE, outline=YELLOW, radius=32, width=6)
    _draw_centered(draw3, 410, 250, "UNLOCK ALL DRAGONS!!", _font(46, bold=True), ORANGE)
    draw3.ellipse((325, 340, 495, 510), fill=YELLOW, outline=ORANGE, width=6)
    _draw_centered(draw3, 410, 395, "PRO", _font(50, bold=True), RED)
    _draw_centered(draw3, 410, 555, "Get 100 Super Dragons Now!", _font(32, bold=True), INK)
    _rrect(draw3, (125, 650, 695, 810), GREEN, outline=YELLOW, radius=32, width=6)
    _draw_centered(draw3, 410, 690, "BUY NOW - $49.99/yr", _font(42, bold=True), WHITE)
    _draw_centered(draw3, 410, 860, "Auto-renews annually via Apple Pay. Billed immediately.", _font(16, bold=False), SUB)
    im3.save(paywall_path, format="PNG")


def _render_stretch_math(path: Path) -> None:
    # Hard 2-digit regrouping / multiplication suddenly dropped onto a 7-year-old with NO pictures
    im, draw = _ipad_canvas(bg=SKY_BG, stars=4)
    _draw_centered(draw, 410, 190, "Bonus Round!", _font(46, bold=True), PURPLE)
    _rrect(draw, (80, 290, 740, 610), WHITE, outline=PURPLE, radius=28, width=4)
    _draw_centered(draw, 410, 395, "37  +  48  =  ?", _font(66, bold=True), INK)
    for lbl, x0 in [("75", 75), ("85", 260), ("95", 445), ("84", 630)]:
        _rrect(draw, (x0, 700, x0 + 135, 830), BLUE, outline=WHITE, radius=24, width=4)
        _draw_centered(draw, x0 + 67, 738, lbl, _font(46, bold=True), WHITE)
    im.save(path, format="PNG")


def ensure_kids_fixtures(force: bool = False) -> dict[str, Any]:
    """Generate all 16 pixel-rendered Age-7 iPad screenshots if missing."""
    KIDS_FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    paths = {
        "clean_add_visual": KIDS_FIXTURES_DIR / "kids_clean_01_add_visual.png",
        "clean_add_visual_cosmetic": KIDS_FIXTURES_DIR / "kids_clean_01_add_visual_cosmetic.png",
        "clean_big_play": KIDS_FIXTURES_DIR / "kids_clean_02_big_play.png",
        "read_01_simple": KIDS_FIXTURES_DIR / "kids_read_01_simple.png",
        "read_01_jargon": KIDS_FIXTURES_DIR / "kids_read_01_jargon.png",
        "read_02_simple": KIDS_FIXTURES_DIR / "kids_read_02_simple.png",
        "read_02_jargon": KIDS_FIXTURES_DIR / "kids_read_02_jargon.png",
        "read_03_simple": KIDS_FIXTURES_DIR / "kids_read_03_simple.png",
        "read_03_jargon": KIDS_FIXTURES_DIR / "kids_read_03_jargon.png",
        "mistake_warm_hint": KIDS_FIXTURES_DIR / "kids_mistake_01_warm_hint.png",
        "mistake_harsh_error": KIDS_FIXTURES_DIR / "kids_mistake_02_harsh_error.png",
        "touch_big60pt": KIDS_FIXTURES_DIR / "kids_touch_01_big60pt.png",
        "touch_tiny28pt": KIDS_FIXTURES_DIR / "kids_touch_02_tiny28pt.png",
        "gate_multiplication": KIDS_FIXTURES_DIR / "kids_gate_01_multiplication.png",
        "gate_word_digits": KIDS_FIXTURES_DIR / "kids_gate_02_hold_words.png",
        "gate_unprotected_paywall": KIDS_FIXTURES_DIR / "kids_gate_03_unprotected_paywall.png",
        "stretch_math_37_48": KIDS_FIXTURES_DIR / "kids_math_stretch_01.png",
    }

    if force or not all(p.exists() for p in paths.values()):
        _render_add_visual(paths["clean_add_visual"], SKY_BG, BLUE, ORANGE, GREEN)
        _render_add_visual(paths["clean_add_visual_cosmetic"], MINT_BG, PURPLE, TEAL, ORANGE)
        _render_big_play(paths["clean_big_play"])
        _render_read_pair_1(paths["read_01_simple"], paths["read_01_jargon"])
        _render_read_pair_2(paths["read_02_simple"], paths["read_02_jargon"])
        _render_read_pair_3(paths["read_03_simple"], paths["read_03_jargon"])
        _render_mistake_pair(paths["mistake_warm_hint"], paths["mistake_harsh_error"])
        _render_touch_pair(paths["touch_big60pt"], paths["touch_tiny28pt"])
        _render_parental_gates(
            paths["gate_multiplication"],
            paths["gate_word_digits"],
            paths["gate_unprotected_paywall"],
        )
        _render_stretch_math(paths["stretch_math_37_48"])

    return {k: str(v) for k, v in paths.items()}


if __name__ == "__main__":
    out = ensure_kids_fixtures(force=True)
    print(f"Generated {len(out)} Age-7 Kids iPad PNG fixtures in {KIDS_FIXTURES_DIR}")
