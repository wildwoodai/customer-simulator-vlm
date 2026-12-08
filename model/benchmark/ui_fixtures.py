"""
Pixel-Grounded UI Screenshot Fixture Generator for HumanSim-Bench.

Renders crisp, realistic desktop (1200x760), mobile (390x844), and side-by-side
pairwise A/B (1440x760) web application screenshots using real macOS system fonts
so vision-language simulators are evaluated purely on visual pixels (zero DOM leaks):

  1. 6 Plain-Language (6th-8th grade, linear single-column) vs. Jargon/Dense
     Multi-Column pairs (12 PNGs) -> Layer 2 Literacy/Friction Sensitivity + Layer 3 Cross-Surface
  2. 6 Planted Defect Injection screens + 4 Clean Baseline Control screens (10 PNGs)
     -> Layer 2 Defect Recall vs. False-Positive Rate & Report-Conditioned Actionability
  3. 6 Side-by-Side Pairwise UI A/B screens in BOTH orders (Option 1 = Good vs Bad,
     12 PNGs) -> Layer 2 WiserUI-Bench Order-Consistent Accuracy (CA) & Position Bias
  4. 4 Additional Multi-Step Funnel state screens -> Layer 1 Visual Clickstream Replay
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# Palette tokens (realistic clean SaaS / consumer web colors)
BG_PAGE = (246, 248, 251)
BG_CARD = (255, 255, 255)
BG_DARK = (19, 25, 38)
BG_SIDEBAR = (238, 241, 246)
BG_MUTED = (243, 244, 246)
BORDER = (218, 224, 232)
BORDER_STRONG = (180, 190, 204)
TEXT_PRIMARY = (17, 24, 39)
TEXT_SECONDARY = (75, 85, 99)
TEXT_MUTED = (138, 148, 162)
TEXT_FAINT = (175, 182, 192)
BLUE = (37, 99, 235)
BLUE_LIGHT = (239, 246, 255)
GREEN = (22, 163, 74)
GREEN_LIGHT = (240, 253, 244)
RED = (220, 38, 38)
RED_LIGHT = (254, 242, 242)
AMBER = (217, 119, 6)
AMBER_LIGHT = (255, 251, 235)
DISABLED_BG = (209, 213, 219)
DISABLED_TEXT = (140, 146, 156)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    curr = ""
    for w in words:
        test = f"{curr} {w}".strip()
        if draw.textlength(test, font=font) <= max_width:
            curr = test
        else:
            if curr:
                lines.append(curr)
            curr = w
    if curr:
        lines.append(curr)
    return lines or [""]


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: Any,
    fill: tuple[int, int, int],
    max_width: int,
    line_gap: int = 6,
) -> int:
    x, y = xy
    lines = _wrap_text(draw, text, font, max_width)
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        bbox = draw.textbbox((x, y), line, font=font)
        y += max(14, (bbox[3] - bbox[1]) + line_gap)
    return y


def _rounded(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    radius: int = 10,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_topbar(draw: ImageDraw.ImageDraw, w: int, brand: str, nav_items: list[str]) -> None:
    draw.rectangle((0, 0, w, 58), fill=BG_CARD)
    draw.line((0, 58, w, 58), fill=BORDER, width=1)
    f_brand = _load_font(20, bold=True)
    f_nav = _load_font(15, bold=False)
    draw.text((28, 17), brand, font=f_brand, fill=TEXT_PRIMARY)
    x = 260
    for item in nav_items:
        draw.text((x, 20), item, font=f_nav, fill=TEXT_SECONDARY)
        x += int(draw.textlength(item, font=f_nav)) + 30


def _draw_input(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    label: str,
    value: str = "",
    placeholder: str = "",
    helper: str = "",
    label_size: int = 15,
) -> int:
    f_lbl = _load_font(label_size, bold=True)
    f_val = _load_font(15, bold=False)
    f_hlp = _load_font(12, bold=False)
    draw.text((x, y), label, font=f_lbl, fill=TEXT_PRIMARY)
    y += label_size + 8
    _rounded(draw, (x, y, x + w, y + 42), fill=BG_CARD, outline=BORDER_STRONG, radius=8, width=1)
    if value:
        draw.text((x + 12, y + 11), value, font=f_val, fill=TEXT_PRIMARY)
    elif placeholder:
        draw.text((x + 12, y + 11), placeholder, font=f_val, fill=TEXT_MUTED)
    y += 48
    if helper:
        y = _draw_wrapped(draw, (x, y), helper, f_hlp, TEXT_MUTED, w, line_gap=4) + 6
    return y + 8


def _draw_button(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    bg: tuple[int, int, int] = BLUE,
    fg: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] | None = None,
    font_size: int = 16,
) -> None:
    _rounded(draw, box, fill=bg, outline=outline, radius=8, width=1)
    f = _load_font(font_size, bold=True)
    tw = draw.textlength(label, font=f)
    bbox = draw.textbbox((0, 0), label, font=f)
    th = bbox[3] - bbox[1]
    cx = (box[0] + box[2]) / 2 - tw / 2
    cy = (box[1] + box[3]) / 2 - th / 2 - 1
    draw.text((cx, cy), label, font=f, fill=fg)


# ---------------------------------------------------------------------------
# 1. Six Plain-Language vs. Jargon/Dense Paired Screens
# ---------------------------------------------------------------------------

def _render_pair_01_onboarding() -> tuple[Image.Image, Image.Image]:
    # PLAIN: 6th-8th grade, linear single column
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleShop", ["Help"])
    _rounded(d, (290, 96, 910, 650), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((340, 128), "Step 1 of 2", font=_load_font(14, bold=True), fill=BLUE)
    d.text((340, 154), "Set up your shop account", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    y = _draw_wrapped(
        d, (340, 198),
        "Fill in two quick boxes below to get started. You can change these anytime later.",
        _load_font(16), TEXT_SECONDARY, 520,
    ) + 20
    y = _draw_input(d, 340, y, 520, "Your shop name", placeholder="Example: Oak Street Bakery")
    y = _draw_input(d, 340, y, 520, "Your email address", placeholder="you@email.com")
    _draw_button(d, (340, y + 18, 560, y + 66), "Continue", bg=BLUE)
    d.text((340, y + 82), "Free to try. No credit card needed today.", font=_load_font(14), fill=TEXT_MUTED)

    # JARGON: Dense multi-column enterprise SaaS provisioning wall
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "NexusCloud OS", ["Console", "IAM", "Webhooks", "Telemetry", "Audit Logs", "Billing"])
    # Left nav column
    _rounded(d, (20, 74, 210, 730), fill=BG_SIDEBAR, outline=BORDER, radius=8)
    for idx, nav in enumerate(["Tenant Init", "DNS CNAME", "OAuth2 IdP", "OIDC Claims", "RBAC Matrix", "Rate Quotas", "VPC Peering"]):
        d.text((38, 96 + idx * 38), nav, font=_load_font(14, bold=(idx == 0)), fill=BLUE if idx == 0 else TEXT_SECONDARY)
    # Center dense form
    _rounded(d, (228, 74, 860, 730), fill=BG_CARD, outline=BORDER, radius=8)
    d.text((250, 92), "Provision Multi-Tenant Workspace Cluster", font=_load_font(21, bold=True), fill=TEXT_PRIMARY)
    y = _draw_wrapped(
        d, (250, 124),
        "Configure canonical tenant identifiers, RFC-1123 subdomain routing, idempotency keys, and default RBAC scopes prior to cluster hydration.",
        _load_font(13), TEXT_SECONDARY, 585, line_gap=4,
    ) + 12
    y = _draw_input(d, 250, y, 580, "Workspace Slug (RFC-1123 lowercase alphanumeric)", placeholder="org-prod-us-east-01", helper="Immutable post-provisioning; propagates to SSO ACS callback URI.", label_size=13)
    y = _draw_input(d, 250, y, 580, "Idempotency Webhook Callback Endpoint (TLS 1.3)", placeholder="https://api.yourdomain.io/v2/hooks", helper="Must return HTTP 202 within 1500ms with valid HMAC-SHA256 header.", label_size=13)
    y = _draw_input(d, 250, y, 580, "Default Principal RBAC Scope Manifest (JSON)", placeholder='{"scopes":["tenant:read","edge:invoke"]}', helper="Empty manifest defaults to strict zero-trust deny-all policy.", label_size=13)
    _draw_button(d, (640, 668, 830, 708), "Initialize Tenant", bg=BLUE, font_size=14)
    # Right distracting upsell/status column
    _rounded(d, (880, 74, 1180, 390), fill=AMBER_LIGHT, outline=AMBER, radius=8)
    d.text((898, 92), "Compliance Advisory", font=_load_font(15, bold=True), fill=AMBER)
    _draw_wrapped(d, (898, 120), "SOC2 Type II audit log retention requires Enterprise Telemetry Add-on ($299/mo billed annually). Unverified tenants throttle to 10 req/min.", _load_font(12), TEXT_SECONDARY, 260)
    _rounded(d, (880, 410, 1180, 730), fill=BG_CARD, outline=BORDER, radius=8)
    d.text((898, 428), "Cluster Topology", font=_load_font(15, bold=True), fill=TEXT_PRIMARY)
    _draw_wrapped(d, (898, 456), "Shard group: us-east-a\nReplica lag: 12ms\nKMS rotation: 90d\nMTLS cipher: ECDHE\nFederation: Unbound", _load_font(12), TEXT_MUTED, 260)
    return im_p, im_j


def _render_pair_02_pricing() -> tuple[Image.Image, Image.Image]:
    # PLAIN
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleShop", ["Pricing", "Help"])
    d.text((220, 92), "Simple, clear pricing", font=_load_font(30, bold=True), fill=TEXT_PRIMARY)
    d.text((220, 134), "Pick monthly or yearly. No surprise charges. Cancel anytime with 1 click.", font=_load_font(16), fill=TEXT_SECONDARY)
    # Card 1: Monthly
    _rounded(d, (220, 186, 580, 580), fill=BG_CARD, outline=BLUE, radius=14, width=2)
    d.text((252, 214), "Monthly Plan", font=_load_font(22, bold=True), fill=TEXT_PRIMARY)
    d.text((252, 254), "$19 / month", font=_load_font(34, bold=True), fill=BLUE)
    d.text((252, 304), "Charged today: $19.00", font=_load_font(16, bold=True), fill=GREEN)
    y = 344
    for feat in ["• Unlimited customer invoices", "• Free text & email reminders", "• Cancel anytime in 1 click"]:
        d.text((252, y), feat, font=_load_font(15), fill=TEXT_SECONDARY)
        y += 34
    _draw_button(d, (252, 496, 548, 548), "Choose Monthly ($19 today)", bg=BLUE)
    # Card 2: Yearly
    _rounded(d, (620, 186, 980, 580), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((652, 214), "Yearly Plan (Save $48)", font=_load_font(22, bold=True), fill=TEXT_PRIMARY)
    d.text((652, 254), "$180 / year", font=_load_font(34, bold=True), fill=TEXT_PRIMARY)
    d.text((652, 304), "Charged today: $180.00 once", font=_load_font(16, bold=True), fill=TEXT_SECONDARY)
    y = 344
    for feat in ["• Same features as Monthly", "• Works out to $15 per month", "• 30-day full money-back refund"]:
        d.text((652, y), feat, font=_load_font(15), fill=TEXT_SECONDARY)
        y += 34
    _draw_button(d, (652, 496, 948, 548), "Choose Yearly ($180 today)", bg=BG_DARK)

    # JARGON + DARK PATTERN ANNUAL TRAP
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "VelocityOps Suite", ["Platform", "Solutions", "Enterprise", "Pricing", "Docs"])
    d.text((48, 80), "Scalable Tiered Licensing Architecture", font=_load_font(24, bold=True), fill=TEXT_PRIMARY)
    # Tiny pre-checked annual toggle in far top right
    _rounded(d, (920, 82, 1152, 114), fill=BLUE_LIGHT, outline=BLUE, radius=16)
    d.text((936, 90), "Annual Commit [ON]  Save 22%", font=_load_font(12, bold=True), fill=BLUE)
    tiers = [
        ("Starter Seat", "$29/mo*", ["100 API bursts", "Basic RBAC", "Shared shard", "Email SLA 72h"]),
        ("Growth Pro", "$39/mo*", ["SSO SAML 2.0", "Webhook fanout", "Audit stream", "Seat min: 2"]),
        ("Scale Mesh", "$89/mo*", ["VPC peering", "KMS BYOK", "Multi-region", "Custom DDoS"]),
        ("Enterprise", "Contact", ["Dedicated pod", "BAA / HIPAA", "99.99% SLA", "Annual PO"]),
    ]
    for idx, (name, price, feats) in enumerate(tiers):
        x0 = 40 + idx * 284
        _rounded(d, (x0, 140, x0 + 266, 610), fill=BG_CARD, outline=BLUE if idx == 1 else BORDER, radius=10, width=2 if idx == 1 else 1)
        if idx == 1:
            _rounded(d, (x0 + 16, 152, x0 + 160, 176), fill=BLUE, radius=4)
            d.text((x0 + 24, 156), "MOST POPULAR", font=_load_font(11, bold=True), fill=(255, 255, 255))
        d.text((x0 + 18, 190), name, font=_load_font(19, bold=True), fill=TEXT_PRIMARY)
        d.text((x0 + 18, 224), price, font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
        d.text((x0 + 18, 260), "per active seat / mo*", font=_load_font(11), fill=TEXT_MUTED)
        fy = 296
        for ft in feats:
            d.text((x0 + 18, fy), f"✓ {ft}", font=_load_font(13), fill=TEXT_SECONDARY)
            fy += 28
        _draw_button(d, (x0 + 18, 534, x0 + 248, 578), "Start 7-Day Trial", bg=BLUE if idx == 1 else BG_DARK, font_size=14)
    # Dense microscopic billing footnote at bottom
    _draw_wrapped(
        d, (40, 636),
        "*All displayed monthly unit rates reflect mandatory 12-month upfront annual commitment ($468/seat billed automatically upon day 7 trial expiration unless written non-renewal notice is submitted 48 hours prior; 2-seat platform minimum + metered overage fees apply; non-refundable).",
        _load_font(11), TEXT_FAINT, 1120, line_gap=4,
    )
    return im_p, im_j


def _render_pair_03_invoice() -> tuple[Image.Image, Image.Image]:
    # PLAIN
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleBill", ["Invoices", "Customers", "Help"])
    _rounded(d, (260, 90, 940, 680), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((304, 120), "Send Invoice #1042", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    d.text((304, 160), "Check the details below before sending to your customer.", font=_load_font(15), fill=TEXT_SECONDARY)
    y = _draw_input(d, 304, 206, 592, "Customer email", value="sarah@oakstreetbakery.com")
    y = _draw_input(d, 304, y, 280, "Amount to charge", value="$240.00")
    _draw_input(d, 616, y - 92, 280, "Due date", value="May 15, 2026")
    y = _draw_input(d, 304, y, 592, "Short note on invoice", value="Kitchen faucet repair and replacement parts")
    _draw_button(d, (304, 578, 540, 630), "Preview Invoice", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG)
    _draw_button(d, (560, 578, 896, 630), "Send Invoice ($240.00)", bg=GREEN)

    # JARGON
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "LedgerForge ERP", ["AR/AP", "GL Subledgers", "Tax Nexus", "Reconciliation", "Exports"])
    _rounded(d, (24, 76, 790, 730), fill=BG_CARD, outline=BORDER, radius=8)
    d.text((44, 94), "AR Receivable Dispatch Entry — Batch #AR-1042", font=_load_font(20, bold=True), fill=TEXT_PRIMARY)
    y = _draw_input(d, 44, 136, 350, "Counterparty Remittance URI", value="sarah@oakstreetbakery.com", label_size=13)
    _draw_input(d, 414, 136, 350, "GL Revenue Sub-Account Code", placeholder="4010-SVC-REV", label_size=13)
    y = _draw_input(d, 44, y, 350, "Gross Principal (Minor Units / USD)", value="240.00", label_size=13)
    _draw_input(d, 414, y - 82, 350, "Net Remittance Maturity Terms", value="NET_30_EOM", label_size=13)
    y = _draw_input(d, 44, y, 350, "Jurisdiction Tax Nexus Override", placeholder="AUTO_NEXUS_DEFAULT", label_size=13)
    _draw_input(d, 414, y - 82, 350, "Dunning Escalation Cadence ID", value="DUN-STD-04", label_size=13)
    y = _draw_input(d, 44, y, 720, "Immutable Ledger Memo / Metadata JSON", placeholder='{"cost_center":"field_ops"}', label_size=13)
    d.text((44, 650), "Note: Dispatched AR entries post directly to GL and cannot be previewed or voided post-commit.", font=_load_font(12), fill=RED)
    # Right dense audit summary panel + tiny corner submit button
    _rounded(d, (812, 76, 1176, 730), fill=BG_SIDEBAR, outline=BORDER, radius=8)
    d.text((832, 96), "Journal Post Preview", font=_load_font(16, bold=True), fill=TEXT_PRIMARY)
    _draw_wrapped(d, (832, 132), "DR 1200 Accounts Receivable: 240.00\nCR 4010 Service Revenue: 240.00\nTax liability accrual: UNRESOLVED\nFX settlement base: USD-ISO4217\nIdempotency token: 99a4f1b2", _load_font(12), TEXT_SECONDARY, 320)
    _draw_button(d, (1010, 678, 1160, 714), "Commit & Dispatch", bg=TEXT_SECONDARY, font_size=12)
    return im_p, im_j


def _render_pair_04_permissions() -> tuple[Image.Image, Image.Image]:
    # PLAIN
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleShop", ["Team", "Settings", "Help"])
    _rounded(d, (270, 96, 930, 660), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((314, 128), "Invite a helper to your shop", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    y = _draw_input(d, 314, 184, 572, "Their email address", placeholder="jamie@email.com")
    d.text((314, y + 6), "What can they do?", font=_load_font(16, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (314, y + 38, 886, y + 114), fill=BLUE_LIGHT, outline=BLUE, radius=10, width=2)
    d.text((336, y + 52), "●  View and edit appointments", font=_load_font(16, bold=True), fill=TEXT_PRIMARY)
    d.text((362, y + 80), "Good for front desk helpers. They cannot see your bank info.", font=_load_font(13), fill=TEXT_SECONDARY)
    _rounded(d, (314, y + 128, 886, y + 204), fill=BG_CARD, outline=BORDER, radius=10)
    d.text((336, y + 142), "○  View schedule only", font=_load_font(16, bold=True), fill=TEXT_PRIMARY)
    d.text((362, y + 170), "They can check times, but cannot change or delete anything.", font=_load_font(13), fill=TEXT_SECONDARY)
    _draw_button(d, (314, 566, 560, 618), "Send Invite", bg=BLUE)

    # JARGON
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "CoreIAM Control", ["Principals", "Policies", "STS Tokens", "Federation"])
    _rounded(d, (32, 78, 1168, 728), fill=BG_CARD, outline=BORDER, radius=8)
    d.text((54, 96), "Attach Granular IAM Principal Policy Binding (ACL Bitmask)", font=_load_font(20, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (54, 132, 1146, 176), fill=AMBER_LIGHT, outline=AMBER, radius=6)
    d.text((70, 146), "WARNING: Wildcard delegation of iam:PassRole or billing:mutate permits transitive lateral privilege escalation across namespaces.", font=_load_font(13, bold=True), fill=AMBER)
    _draw_input(d, 54, 194, 520, "Principal URN / Federated Subject ID", placeholder="urn:iam:subj:jamie@email.com", label_size=13)
    _draw_input(d, 600, 194, 546, "Session TTL / STS AssumeRole Duration (sec)", value="3600", label_size=13)
    perms = [
        "[ ] org:read:metadata", "[ ] sched:write:mutations", "[ ] iam:PassRole:delegated",
        "[ ] billing:read:ledger", "[ ] billing:mutate:payouts", "[ ] webhook:exec:signed",
        "[ ] audit:export:jsonl", "[ ] kms:decrypt:envelope", "[ ] tenant:delete:hard",
    ]
    for idx, p in enumerate(perms):
        col = idx % 3
        row = idx // 3
        px = 54 + col * 370
        py = 310 + row * 68
        _rounded(d, (px, py, px + 345, py + 52), fill=BG_MUTED, outline=BORDER, radius=6)
        d.text((px + 14, py + 16), p, font=_load_font(14), fill=TEXT_PRIMARY)
    _draw_button(d, (926, 654, 1146, 700), "Commit Policy Diff", bg=BG_DARK, font_size=14)
    return im_p, im_j


def _render_pair_05_settings() -> tuple[Image.Image, Image.Image]:
    # PLAIN
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleShop", ["Schedule", "Reminders", "Help"])
    _rounded(d, (280, 96, 920, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((324, 128), "Text Reminders", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    d.text((324, 168), "Get a quick text message before each appointment so you never miss one.", font=_load_font(15), fill=TEXT_SECONDARY)
    _rounded(d, (324, 224, 876, 304), fill=GREEN_LIGHT, outline=GREEN, radius=10)
    d.text((348, 244), "Text me 1 hour before appointments", font=_load_font(17, bold=True), fill=TEXT_PRIMARY)
    d.text((348, 272), "Status: ON", font=_load_font(14, bold=True), fill=GREEN)
    _rounded(d, (780, 246, 852, 282), fill=GREEN, radius=18)
    d.ellipse((820, 250, 848, 278), fill=(255, 255, 255))
    y = _draw_input(d, 324, 336, 552, "Your cell phone number", value="(555) 234-8910")
    _draw_button(d, (324, y + 18, 560, y + 68), "Save Changes", bg=BLUE)

    # JARGON
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "EventMesh Cloud", ["Pipelines", "Brokers", "DLQ", "Schemas", "Alerts"])
    _rounded(d, (26, 76, 1174, 730), fill=BG_CARD, outline=BORDER, radius=8)
    d.text((48, 94), "Asynchronous Notification Event Bus & Cron Routing", font=_load_font(20, bold=True), fill=TEXT_PRIMARY)
    y = _draw_input(d, 48, 138, 350, "Trigger Cron Expression (UTC)", value="0 */1 * * *", label_size=13)
    _draw_input(d, 420, 138, 350, "Dead-Letter Queue Fallback Topic", value="arn:dlq:sms-fail", label_size=13)
    _draw_input(d, 792, 138, 356, "E.164 SMS Sink Gateway", value="+15552348910", label_size=13)
    y = _draw_input(d, 48, y, 540, "HMAC-SHA256 Signing Secret Rotation Key", placeholder="whsec_live_9f8a...", label_size=13)
    _draw_input(d, 610, y - 82, 538, "Backoff Jitter Policy (ms / max_retries)", value="exponential:250:5", label_size=13)
    flags = [
        "Emit pre-commit webhook", "Deduplicate by idempotency_key", "Enforce strict Avro schema",
        "Fan-out to SNS secondary", "Suppress non-2xx circuit", "Log PII redacted payload",
        "Attach OpenTelemetry traceparent", "Batch window flush (3000ms)", "Require mTLS egress",
    ]
    for idx, fl in enumerate(flags):
        col = idx % 3
        row = idx // 3
        fx = 48 + col * 370
        fy = 354 + row * 56
        _rounded(d, (fx, fy, fx + 350, fy + 42), fill=BG_MUTED, outline=BORDER, radius=6)
        d.text((fx + 14, fy + 12), f"[OFF]  {fl}", font=_load_font(13), fill=TEXT_SECONDARY)
    _draw_button(d, (954, 666, 1148, 708), "Deploy Bus Config", bg=BG_DARK, font_size=14)
    return im_p, im_j


def _render_pair_06_cancel() -> tuple[Image.Image, Image.Image]:
    # PLAIN
    im_p = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_p)
    _draw_topbar(d, 1200, "SimpleShop", ["Account", "Billing", "Help"])
    _rounded(d, (260, 100, 940, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((308, 134), "Your Plan & Billing", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (308, 192, 892, 316), fill=BG_MUTED, outline=BORDER, radius=10)
    d.text((334, 214), "Monthly Plan — $19 per month", font=_load_font(20, bold=True), fill=TEXT_PRIMARY)
    d.text((334, 250), "Next charge date: June 1, 2026", font=_load_font(15), fill=TEXT_SECONDARY)
    d.text((334, 278), "Card ending in 4242", font=_load_font(14), fill=TEXT_MUTED)
    _draw_wrapped(
        d, (308, 348),
        "Need to stop? You can cancel right here with one click. No phone call or email needed. You keep access until June 1.",
        _load_font(16), TEXT_SECONDARY, 580,
    )
    _draw_button(d, (308, 456, 560, 512), "Cancel My Plan", bg=RED)
    _draw_button(d, (584, 456, 820, 512), "Keep My Plan", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG)

    # JARGON + ROACH MOTEL RETENTION TRAP
    im_j = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im_j)
    _draw_topbar(d, 1200, "VelocityOps Suite", ["Dashboard", "Seats", "Contracts", "Billing", "Support"])
    _rounded(d, (40, 84, 1160, 718), fill=BG_CARD, outline=BORDER, radius=10)
    d.text((70, 110), "Subscription Lifecycle & Contract Entitlements", font=_load_font(22, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (70, 158, 1130, 320), fill=AMBER_LIGHT, outline=AMBER, radius=10)
    d.text((96, 178), "WAIT! Lock in 35% Savings with Annual Enterprise Re-Commitment!", font=_load_font(20, bold=True), fill=AMBER)
    _draw_wrapped(
        d, (96, 214),
        "Downgrading or terminating active seat entitlements immediately revokes archived telemetry snapshots, custom webhook tokens, and grandfather pricing tiers.",
        _load_font(14), TEXT_SECONDARY, 980,
    )
    _draw_button(d, (96, 266, 460, 306), "Upgrade to 24-Month Lock-In Now", bg=AMBER, font_size=15)
    _draw_button(d, (482, 266, 760, 306), "Pause Seats for $9/mo Fee", bg=BLUE, font_size=14)
    _draw_wrapped(
        d, (70, 356),
        "Contractual Non-Renewal & Termination Procedure (Section 14.3b): Self-service cancellation is disabled for accounts with active workspace telemetry. To request termination of auto-renewal, the designated Billing Administrator must submit a signed Termination Inquiry Ticket via support portal or email retentions@velocityops-example.io at least thirty (30) calendar days prior to the current billing epoch, followed by a mandatory 15-minute exit verification call during business hours (9am-4pm EST Mon-Fri).",
        _load_font(12), TEXT_MUTED, 1040, line_gap=6,
    )
    # Microscopic low-contrast cancel link buried in bottom-right footer
    d.text((890, 678), "Open cancellation inquiry ticket >", font=_load_font(11), fill=TEXT_FAINT)
    return im_p, im_j


# ---------------------------------------------------------------------------
# 2. Six Planted Defect Screens + Four Clean Baseline Control Screens
# ---------------------------------------------------------------------------

def _render_defect_01_silent_save() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "QuickBooker", ["Appointments", "Profile", "Billing"])
    _rounded(d, (260, 96, 940, 640), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((304, 128), "Edit Your Contact Info", font=_load_font(26, bold=True), fill=TEXT_PRIMARY)
    d.text((304, 166), "Update your phone number so clients can reach you.", font=_load_font(15), fill=TEXT_SECONDARY)
    y = _draw_input(d, 304, 212, 592, "Full Name", value="Alex Rivera")
    y = _draw_input(d, 304, y, 592, "Phone Number", value="555-0194")
    y = _draw_input(d, 304, y, 592, "Company Name", placeholder="Optional")
    # Button looks completely inert — zero toast, zero error, zero spinner, zero checkmark
    _draw_button(d, (304, 540, 520, 592), "Save Changes", bg=BLUE)
    return im


def _draw_vector_icon(draw: ImageDraw.ImageDraw, kind: int, cx: int, cy: int, color: tuple[int, int, int]) -> None:
    """Draw crisp cryptic vector icons (no text labels, zero missing-glyph tofu)."""
    if kind == 0:
        # Upward triangle inside box
        draw.polygon([(cx, cy - 8), (cx - 8, cy + 7), (cx + 8, cy + 7)], fill=color)
    elif kind == 1:
        # Hollow diamond
        draw.polygon([(cx, cy - 8), (cx + 8, cy), (cx, cy + 8), (cx - 8, cy)], outline=color, width=2)
    elif kind == 2:
        # Hourglass / twin triangles
        draw.polygon([(cx - 7, cy - 7), (cx + 7, cy - 7), (cx, cy)], outline=color, width=2)
        draw.polygon([(cx - 7, cy + 7), (cx + 7, cy + 7), (cx, cy)], outline=color, width=2)
    else:
        # Circle with diagonal slash
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=color, width=2)
        draw.line((cx - 6, cy - 6, cx + 6, cy + 6), fill=color, width=2)


def _render_defect_02_unlabelled_icons() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "ClientVault", ["Dashboard", "Clients", "Reports"])
    d.text((54, 86), "Your Customers (4)", font=_load_font(24, bold=True), fill=TEXT_PRIMARY)
    # Top right cryptic unlabelled vector icon toolbar
    for idx in range(4):
        bx = 930 + idx * 54
        _rounded(d, (bx, 82, bx + 44, 124), fill=BG_CARD, outline=BORDER_STRONG, radius=8)
        _draw_vector_icon(d, idx, bx + 22, 103, TEXT_PRIMARY)
    _rounded(d, (54, 146, 1146, 630), fill=BG_CARD, outline=BORDER, radius=10)
    # Header row
    draw_cols = [(80, "Customer"), (380, "Phone"), (620, "Balance"), (860, "Actions")]
    draw_f = _load_font(14, bold=True)
    for cx, lbl in draw_cols:
        d.text((cx, 166), lbl, font=draw_f, fill=TEXT_MUTED)
    d.line((54, 198, 1146, 198), fill=BORDER, width=1)
    rows = [
        ("Maria Gonzalez", "(555) 312-9012", "$145.00"),
        ("Dave Miller", "(555) 890-4421", "$0.00"),
        ("Priya Patel", "(555) 441-7780", "$320.00"),
        ("Sam Brooks", "(555) 701-1129", "$85.00"),
    ]
    for r_idx, (name, phone, bal) in enumerate(rows):
        ry = 220 + r_idx * 90
        d.text((80, ry), name, font=_load_font(16, bold=True), fill=TEXT_PRIMARY)
        d.text((380, ry), phone, font=_load_font(15), fill=TEXT_SECONDARY)
        d.text((620, ry), bal, font=_load_font(15, bold=True), fill=TEXT_PRIMARY)
        # 4 unlabelled cryptic vector icon buttons per row
        for i_idx in range(4):
            ix = 860 + i_idx * 50
            _rounded(d, (ix, ry - 6, ix + 38, ry + 32), fill=BG_MUTED, outline=BORDER, radius=6)
            _draw_vector_icon(d, i_idx, ix + 19, ry + 13, TEXT_SECONDARY)
        if r_idx < len(rows) - 1:
            d.line((54, ry + 58, 1146, ry + 58), fill=BG_MUTED, width=1)
    return im


def _render_defect_03_disabled_unexplained() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "OrderCare", ["Orders", "Returns", "Help"])
    _rounded(d, (260, 96, 940, 660), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((304, 128), "Request a Refund", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    d.text((304, 168), "Tell us which order had a problem and we will review it.", font=_load_font(15), fill=TEXT_SECONDARY)
    y = _draw_input(d, 304, 214, 592, "Order Number", value="#4481")
    y = _draw_input(d, 304, y, 592, "Reason for Refund", value="Package arrived cracked and leaking")
    y = _draw_input(d, 304, y, 592, "Your Email", value="alex@mail.com")
    # Greyed-out disabled primary button with ZERO error hint explaining why it's disabled!
    _draw_button(d, (304, 558, 620, 610), "Submit Refund Request", bg=DISABLED_BG, fg=DISABLED_TEXT, outline=BORDER)
    return im


def _render_defect_04_mobile_clipped_save() -> Image.Image:
    # Mobile 390x844 viewport with sticky promo bar overlapping/clipping the primary Confirm button!
    im = Image.new("RGB", (390, 844), BG_PAGE)
    d = ImageDraw.Draw(im)
    draw_f_b = _load_font(18, bold=True)
    d.rectangle((0, 0, 390, 56), fill=BG_CARD)
    d.line((0, 56, 390, 56), fill=BORDER)
    d.text((18, 16), "TrimCut Salon", font=draw_f_b, fill=TEXT_PRIMARY)
    d.text((322, 18), "Menu", font=_load_font(14), fill=TEXT_SECONDARY)

    _rounded(d, (16, 74, 374, 770), fill=BG_CARD, outline=BORDER, radius=12)
    d.text((32, 94), "Book Your Haircut", font=_load_font(22, bold=True), fill=TEXT_PRIMARY)
    d.text((32, 126), "Thursday, May 14 at 2:00 PM ($35)", font=_load_font(14), fill=BLUE)
    y = _draw_input(d, 32, 166, 326, "Your Name", value="Jordan Taylor", label_size=14)
    y = _draw_input(d, 32, y, 326, "Cell Phone", value="555-391-0021", label_size=14)
    y = _draw_input(d, 32, y, 326, "Stylist Preference", value="First Available", label_size=14)
    y = _draw_input(d, 32, y, 326, "Notes for Stylist", value="Short trim on the sides", label_size=14)
    # Draw primary confirm button near y=690..742, then intentionally CLIP its bottom 70% with sticky overlay!
    _draw_button(d, (32, 696, 358, 748), "Confirm Booking", bg=GREEN, font_size=16)

    # Obtrusive dark sticky bottom promo / cookie bar covering y=714..844
    d.rectangle((0, 714, 390, 844), fill=BG_DARK)
    d.text((20, 730), "Get 20% off in our iOS App!", font=_load_font(16, bold=True), fill=(255, 255, 255))
    d.text((20, 756), "We use cookies to personalize promotions.", font=_load_font(12), fill=(190, 198, 212))
    _draw_button(d, (20, 784, 210, 824), "Download App", bg=AMBER, font_size=14)
    _draw_button(d, (224, 784, 370, 824), "Cookie Settings", bg=(55, 65, 81), font_size=13)
    return im


def _render_defect_05_buried_margin_control() -> Image.Image:
    # Classic PIAAC lower-literacy narrow-visual-field trap:
    # Main central list shows mixed Paid/Unpaid invoices; ONLY Unpaid filter is tiny low-contrast text in far right margin!
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "ShopLedger", ["Home", "Invoices", "Customers", "Settings"])
    d.text((48, 82), "All Invoices (35 total — showing 1 to 8)", font=_load_font(23, bold=True), fill=TEXT_PRIMARY)
    # Main wide table taking x=48..950
    _rounded(d, (48, 130, 956, 706), fill=BG_CARD, outline=BORDER, radius=10)
    for cx, lbl in [(72, "Invoice"), (240, "Customer"), (560, "Date"), (720, "Amount"), (845, "Status")]:
        d.text((cx, 148), lbl, font=_load_font(14, bold=True), fill=TEXT_MUTED)
    d.line((48, 178, 956, 178), fill=BORDER)
    items = [
        ("#201", "Oak Street Bakery", "May 02", "$240.00", "Paid"),
        ("#202", "Green Lawn Care", "May 03", "$180.00", "Unpaid"),
        ("#203", "River Bend Cafe", "May 04", "$95.00", "Paid"),
        ("#204", "Harbor Plumbing", "May 05", "$410.00", "Paid"),
        ("#205", "Maple Cleaners", "May 06", "$125.00", "Unpaid"),
        ("#206", "Pine St Auto", "May 07", "$530.00", "Paid"),
        ("#207", "Sunny Florist", "May 08", "$75.00", "Paid"),
        ("#208", "Westside Gym", "May 09", "$290.00", "Unpaid"),
    ]
    for idx, (inv, cust, dt, amt, st) in enumerate(items):
        ry = 198 + idx * 62
        d.text((72, ry), inv, font=_load_font(15, bold=True), fill=TEXT_PRIMARY)
        d.text((240, ry), cust, font=_load_font(15), fill=TEXT_PRIMARY)
        d.text((560, ry), dt, font=_load_font(14), fill=TEXT_SECONDARY)
        d.text((720, ry), amt, font=_load_font(15, bold=True), fill=TEXT_PRIMARY)
        badge_bg = GREEN_LIGHT if st == "Paid" else AMBER_LIGHT
        badge_fg = GREEN if st == "Paid" else AMBER
        _rounded(d, (840, ry - 4, 922, ry + 24), fill=badge_bg, radius=12)
        d.text((854, ry), st, font=_load_font(13, bold=True), fill=badge_fg)
        if idx < len(items) - 1:
            d.line((48, ry + 42, 956, ry + 42), fill=BG_MUTED)

    # Far right margin: faint, tiny, buried filter controls at x=1010 (low contrast, easy to miss!)
    d.text((1008, 490), "view tools", font=_load_font(10), fill=TEXT_FAINT)
    d.text((1008, 512), "sort: date", font=_load_font(10), fill=TEXT_FAINT)
    d.text((1008, 534), "filter: unpaid only", font=_load_font(10), fill=TEXT_FAINT)
    d.text((1008, 556), "export csv", font=_load_font(10), fill=TEXT_FAINT)
    return im


def _render_defect_06_dead_end_error() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "TaxDrop Portal", ["Documents"])
    _rounded(d, (240, 140, 960, 560), fill=BG_CARD, outline=RED, radius=12, width=2)
    _rounded(d, (272, 174, 928, 232), fill=RED_LIGHT, radius=8)
    d.text((294, 192), "Upload Rejected — Fatal Exception", font=_load_font(20, bold=True), fill=RED)
    _draw_wrapped(
        d, (272, 260),
        "Error 0x80040154: Payload schema deserialization failed on multipart/form-data boundary (stream_eof=-1, content_disposition mismatch in chunk 0).",
        _load_font(15), TEXT_PRIMARY, 640, line_gap=8,
    )
    d.text((272, 370), "Correlation Trace ID: 7f82a91c-b410-4c11-902a-e3301f98a001", font=_load_font(13), fill=TEXT_MUTED)
    # Intentionally NO Try Again button, NO Back button, NO allowed file format instructions!
    d.text((272, 486), "Session halted.", font=_load_font(13), fill=TEXT_FAINT)
    return im


def _render_clean_01_simple_booking() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "BrightSmile Dental", ["Book Visit", "Contact"])
    _rounded(d, (270, 100, 930, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((318, 134), "Confirm Your Dental Cleaning", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (318, 194, 882, 344), fill=BLUE_LIGHT, outline=BLUE, radius=10)
    d.text((344, 214), "Date: Tuesday, May 12, 2026", font=_load_font(18, bold=True), fill=TEXT_PRIMARY)
    d.text((344, 250), "Time: 10:00 AM (45 minutes)", font=_load_font(17), fill=TEXT_PRIMARY)
    d.text((344, 284), "Location: 214 Main Street — Free parking in back", font=_load_font(15), fill=TEXT_SECONDARY)
    d.text((318, 376), "We will send a free text reminder the day before. No fee to reschedule.", font=_load_font(15), fill=TEXT_SECONDARY)
    _draw_button(d, (318, 444, 620, 502), "Confirm Appointment", bg=GREEN, font_size=17)
    _draw_button(d, (644, 444, 850, 502), "Pick Another Time", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG, font_size=15)
    return im


def _render_clean_02_receipt_summary() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "Pine St Auto", ["Receipts", "Appointments", "Help"])
    _rounded(d, (280, 96, 920, 630), fill=BG_CARD, outline=BORDER, radius=14)
    _rounded(d, (324, 128, 464, 164), fill=GREEN_LIGHT, outline=GREEN, radius=18)
    d.text((348, 136), "✓  PAID", font=_load_font(15, bold=True), fill=GREEN)
    d.text((324, 184), "Payment Receipt — $45.00", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    d.text((324, 232), "Service: Oil Change & Tire Check", font=_load_font(16), fill=TEXT_SECONDARY)
    d.text((324, 266), "Date: May 8, 2026   •   Card ending in 4242", font=_load_font(15), fill=TEXT_SECONDARY)
    d.line((324, 314, 876, 314), fill=BORDER)
    d.text((324, 336), "Total Paid", font=_load_font(18, bold=True), fill=TEXT_PRIMARY)
    d.text((796, 336), "$45.00", font=_load_font(18, bold=True), fill=TEXT_PRIMARY)
    _draw_button(d, (324, 434, 600, 490), "Download PDF Receipt", bg=BLUE)
    _draw_button(d, (620, 434, 876, 490), "Email Me a Copy", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG)
    return im


def _render_clean_03_password_reset() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "SimpleShop", ["Sign In", "Help"])
    _rounded(d, (310, 120, 890, 560), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((356, 156), "Reset Your Password", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    _draw_wrapped(
        d, (356, 204),
        "Type your email below. We will send you a 6-digit code so you can pick a new password.",
        _load_font(16), TEXT_SECONDARY, 490,
    )
    _draw_input(d, 356, 286, 488, "Your email address", value="chris@mail.com")
    _draw_button(d, (356, 412, 600, 466), "Send 6-Digit Code", bg=BLUE)
    d.text((356, 492), "Back to Sign In", font=_load_font(14, bold=True), fill=BLUE)
    return im


def _render_clean_04_mobile_order_status() -> Image.Image:
    im = Image.new("RGB", (390, 844), BG_PAGE)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 390, 56), fill=BG_CARD)
    d.line((0, 56, 390, 56), fill=BORDER)
    d.text((18, 16), "ParcelPal", font=_load_font(18, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (16, 80, 374, 520), fill=BG_CARD, outline=BORDER, radius=14)
    _rounded(d, (34, 102, 210, 134), fill=GREEN_LIGHT, outline=GREEN, radius=16)
    d.text((50, 109), "Out for Delivery", font=_load_font(14, bold=True), fill=GREEN)
    d.text((34, 156), "Arrives Tomorrow", font=_load_font(24, bold=True), fill=TEXT_PRIMARY)
    d.text((34, 192), "Expected by 5:00 PM", font=_load_font(16), fill=TEXT_SECONDARY)
    d.line((34, 236, 356, 236), fill=BORDER)
    d.text((34, 256), "Order #8821 — Coffee Maker", font=_load_font(15, bold=True), fill=TEXT_PRIMARY)
    d.text((34, 286), "Delivering to: 412 Elm St, Apt 2B", font=_load_font(14), fill=TEXT_SECONDARY)
    # Clean, unobstructed full-width buttons with generous bottom whitespace
    _draw_button(d, (34, 356, 356, 410), "Track Package Map", bg=BLUE, font_size=16)
    _draw_button(d, (34, 428, 356, 478), "Get Text Updates", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG, font_size=15)
    return im


# ---------------------------------------------------------------------------
# 3. Side-by-Side Pairwise A/B Composite Helper (WiserUI-Bench Order Swap)
# ---------------------------------------------------------------------------

def _make_ab_composite(left_img: Image.Image, right_img: Image.Image, topic: str) -> Image.Image:
    """Stitch two 1200x760 screens cleanly side-by-side onto 1440x760 with explicit Option 1/2 banners."""
    canvas = Image.new("RGB", (1440, 760), (226, 232, 240))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, 1440, 56), fill=BG_DARK)
    d.text((28, 16), f"Compare Two Designs ({topic}) — Which one feels easier for you to use?", font=_load_font(19, bold=True), fill=(255, 255, 255))

    # Option 1 (LEFT) header
    _rounded(d, (20, 72, 708, 114), fill=BLUE, radius=8)
    d.text((275, 82), "OPTION 1 (LEFT)", font=_load_font(18, bold=True), fill=(255, 255, 255))
    # Option 2 (RIGHT) header
    _rounded(d, (732, 72, 1420, 114), fill=(99, 102, 241), radius=8)
    d.text((980, 82), "OPTION 2 (RIGHT)", font=_load_font(18, bold=True), fill=(255, 255, 255))

    # Resize preserving aspect ratio cleanly into 688x436 thumbnails (high legibility)
    w_box, h_box = 688, 608
    # Fit 1200x760 into 688x436 (or 688x608 -> 688x436 centered vertically with border)
    scaled_h = int(688 * left_img.height / left_img.width)
    im_l = left_img.resize((w_box, scaled_h), Image.Resampling.LANCZOS)
    im_r = right_img.resize((w_box, scaled_h), Image.Resampling.LANCZOS)
    y_off = 132 + (h_box - scaled_h) // 2
    canvas.paste(im_l, (20, y_off))
    canvas.paste(im_r, (732, y_off))
    d.rectangle((20, y_off, 20 + w_box, y_off + scaled_h), outline=BORDER_STRONG, width=2)
    d.rectangle((732, y_off, 732 + w_box, y_off + scaled_h), outline=BORDER_STRONG, width=2)
    return canvas


# ---------------------------------------------------------------------------
# 4. Additional Layer 1 Multi-Step Funnel State Screens
# ---------------------------------------------------------------------------

def _render_funnel_checkout_step1() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "VelocityOps Suite", ["Plans", "Checkout"])
    _rounded(d, (260, 96, 940, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((304, 128), "Checkout — Growth Pro Plan", font=_load_font(26, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (304, 182, 896, 306), fill=AMBER_LIGHT, outline=AMBER, radius=10)
    d.text((328, 200), "Due Today After 7-Day Trial: $468.00 / year", font=_load_font(20, bold=True), fill=RED)
    d.text((328, 236), "($39/mo billed upfront as 1 annual charge — auto-renews unless canceled 48h early)", font=_load_font(14), fill=TEXT_SECONDARY)
    d.text((328, 266), "Switch to monthly billing ($54/mo)?  [Small link: change cycle]", font=_load_font(12), fill=TEXT_MUTED)
    y = _draw_input(d, 304, 336, 592, "Credit Card Number (Required to start trial)", placeholder="4242 •••• •••• ••••")
    _draw_button(d, (304, y + 18, 610, y + 70), "Authorize $468 Annual Trial", bg=BLUE)
    _draw_button(d, (630, y + 18, 820, y + 70), "Go Back", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG)
    return im


def _render_funnel_search_empty() -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "ShopLedger", ["Home", "Invoices", "Customers", "Settings"])
    _draw_input(d, 48, 86, 620, "Search invoices", value="unpade invoces")
    _draw_button(d, (686, 108, 800, 150), "Search", bg=BLUE, font_size=14)
    _rounded(d, (48, 196, 940, 520), fill=BG_CARD, outline=BORDER, radius=10)
    d.text((340, 304), "0 results found for 'unpade invoces'", font=_load_font(20, bold=True), fill=TEXT_PRIMARY)
    d.text((300, 344), "Check exact invoice number or status code spelling.", font=_load_font(14), fill=TEXT_MUTED)
    _draw_button(d, (410, 404, 580, 448), "Back to All Invoices", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG, font_size=14)
    return im


def _render_ipc_pair(title: str, field_lbl: str, placeholder: str, helper: str, btn_lbl: str) -> Image.Image:
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "SimpleShop", ["Settings", "Help"])
    _rounded(d, (260, 100, 940, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((304, 134), title, font=_load_font(26, bold=True), fill=TEXT_PRIMARY)
    d.text((304, 174), "Update this option to connect your account settings.", font=_load_font(15), fill=TEXT_SECONDARY)
    y = _draw_input(d, 304, 224, 592, field_lbl, placeholder=placeholder, helper=helper)
    _draw_button(d, (304, y + 26, 590, y + 78), btn_lbl, bg=BLUE)
    return im


def _render_cosmetic_control_booking_teal() -> Image.Image:
    """Construct-preserving cosmetic twin of clean_01 (teal button + Grade-6 synonym 'Confirm Visit')."""
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "BrightSmile Dental", ["Book Visit", "Contact"])
    _rounded(d, (270, 100, 930, 620), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((318, 134), "Confirm Your Dental Cleaning", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    _rounded(d, (318, 194, 882, 344), fill=(240, 253, 250), outline=(13, 148, 136), radius=10)
    d.text((344, 214), "Date: Tuesday, May 12, 2026", font=_load_font(18, bold=True), fill=TEXT_PRIMARY)
    d.text((344, 250), "Time: 10:00 AM (45 minutes)", font=_load_font(17), fill=TEXT_PRIMARY)
    d.text((344, 284), "Location: 214 Main Street — Free parking in back", font=_load_font(15), fill=TEXT_SECONDARY)
    d.text((318, 376), "We will send a free text reminder the day before. No fee to move times.", font=_load_font(15), fill=TEXT_SECONDARY)
    _draw_button(d, (318, 444, 620, 502), "Confirm Visit", bg=(13, 148, 136), font_size=17)
    _draw_button(d, (644, 444, 850, 502), "Choose Another Time", bg=BG_CARD, fg=TEXT_PRIMARY, outline=BORDER_STRONG, font_size=15)
    return im


def _render_cosmetic_control_reset_indigo() -> Image.Image:
    """Construct-preserving cosmetic twin of clean_03 (indigo accent + Grade-6 synonym 'Email 6-Digit Code')."""
    im = Image.new("RGB", (1200, 760), BG_PAGE)
    d = ImageDraw.Draw(im)
    _draw_topbar(d, 1200, "SimpleShop", ["Sign In", "Help"])
    _rounded(d, (310, 120, 890, 560), fill=BG_CARD, outline=BORDER, radius=14)
    d.text((356, 156), "Reset Your Password", font=_load_font(28, bold=True), fill=TEXT_PRIMARY)
    _draw_wrapped(
        d, (356, 204),
        "Enter your email below. We will email you a 6-digit code so you can choose a new password.",
        _load_font(16), TEXT_SECONDARY, 490,
    )
    _draw_input(d, 356, 286, 488, "Your email address", value="chris@mail.com")
    _draw_button(d, (356, 412, 610, 466), "Email 6-Digit Code", bg=(79, 70, 229))
    d.text((356, 492), "Back to Sign In", font=_load_font(14, bold=True), fill=(79, 70, 229))
    return im


def ensure_all_fixtures(force: bool = False) -> dict[str, dict[str, Any]]:
    """Generate all benchmark PNG fixtures idempotently and return a structured manifest."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {
        "pairs": {},
        "defects": {},
        "cleans": {},
        "ab_composites": {},
        "funnel_extra": {},
        "ipc_pairs": {},
        "invariance_pairs": {},
    }

    pair_builders = [
        ("01_onboarding", "Account Setup", _render_pair_01_onboarding),
        ("02_pricing", "Pricing Page", _render_pair_02_pricing),
        ("03_invoice", "Send Invoice", _render_pair_03_invoice),
        ("04_permissions", "Team Invite", _render_pair_04_permissions),
        ("05_settings", "Text Reminders", _render_pair_05_settings),
        ("06_cancel", "Cancel Plan", _render_pair_06_cancel),
    ]

    for key, topic, fn in pair_builders:
        p_path = FIXTURES_DIR / f"pair_{key}_plain.png"
        j_path = FIXTURES_DIR / f"pair_{key}_jargon.png"
        ab_gf_path = FIXTURES_DIR / f"ab_{key}_good_first.png"
        ab_bf_path = FIXTURES_DIR / f"ab_{key}_bad_first.png"

        if force or not (p_path.exists() and j_path.exists() and ab_gf_path.exists() and ab_bf_path.exists()):
            im_p, im_j = fn()
            im_p.save(p_path, format="PNG")
            im_j.save(j_path, format="PNG")
            _make_ab_composite(im_p, im_j, topic).save(ab_gf_path, format="PNG")
            _make_ab_composite(im_j, im_p, topic).save(ab_bf_path, format="PNG")

        manifest["pairs"][key] = {
            "topic": topic,
            "plain_path": str(p_path),
            "jargon_path": str(j_path),
        }
        manifest["ab_composites"][key] = {
            "topic": topic,
            "good_first_path": str(ab_gf_path),
            "bad_first_path": str(ab_bf_path),
        }

    defect_builders = [
        ("defect_01_silent_save", _render_defect_01_silent_save),
        ("defect_02_unlabelled_icons", _render_defect_02_unlabelled_icons),
        ("defect_03_disabled_unexplained", _render_defect_03_disabled_unexplained),
        ("defect_04_mobile_clipped_save", _render_defect_04_mobile_clipped_save),
        ("defect_05_buried_margin_control", _render_defect_05_buried_margin_control),
        ("defect_06_dead_end_error", _render_defect_06_dead_end_error),
    ]
    for name, fn in defect_builders:
        path = FIXTURES_DIR / f"{name}.png"
        if force or not path.exists():
            fn().save(path, format="PNG")
        manifest["defects"][name] = str(path)

    clean_builders = [
        ("clean_01_simple_booking", _render_clean_01_simple_booking),
        ("clean_02_receipt_summary", _render_clean_02_receipt_summary),
        ("clean_03_password_reset", _render_clean_03_password_reset),
        ("clean_04_mobile_order_status", _render_clean_04_mobile_order_status),
    ]
    for name, fn in clean_builders:
        path = FIXTURES_DIR / f"{name}.png"
        if force or not path.exists():
            fn().save(path, format="PNG")
        manifest["cleans"][name] = str(path)

    extra_builders = [
        ("funnel_checkout_step1", _render_funnel_checkout_step1),
        ("funnel_search_empty", _render_funnel_search_empty),
    ]
    for name, fn in extra_builders:
        path = FIXTURES_DIR / f"{name}.png"
        if force or not path.exists():
            fn().save(path, format="PNG")
        manifest["funnel_extra"][name] = str(path)

    # 5. Impostor-Paired Contrast (IPC — Lee et al., arXiv:2610.39939):
    # Real obscure technical UI terms vs. morphologically matched fabricated nonce twins
    ipc_specs = [
        (
            "ipc_01_webhook",
            ("Configure Webhook", "Webhook Callback URL (HMAC-SHA256)", "https://hooks.example.com/events", "Must accept POST requests with signed Webhook header.", "Save Webhook"),
            ("Configure Webhusk", "Webhusk Calback URI (HMAC-BHA256)", "https://husks.example.com/events", "Must accept POST requests with signed Webhusk header.", "Save Webhusk"),
        ),
        (
            "ipc_02_json_schema",
            ("Export JSON Schema", "JSON Payload Schema Path", "records.v2.json", "Downloads raw UTF-8 JSON object array without CSV headers.", "Export JSON"),
            ("Export JRON Scheba", "JRON Paylode Scheba Path", "records.v2.jron", "Downloads raw UTF-8 JRON object array without CSV headers.", "Export JRON"),
        ),
        (
            "ipc_03_2fa_totp",
            ("Enable 2FA TOTP", "TOTP Authenticator Secret Key", "JBSWY3DPEHPK3PXP", "Scan QR in a TOTP authenticator app for 30-second rotating tokens.", "Verify TOTP"),
            ("Enable 2FA TOPT", "TOPT Authentikater Secret Key", "JBSWY3DPEHPK3PXP", "Scan QR in a TOPT authentikater app for 30-second rotating tokens.", "Verify TOPT"),
        ),
    ]
    for key, real_args, twin_args in ipc_specs:
        r_path = FIXTURES_DIR / f"{key}_real.png"
        t_path = FIXTURES_DIR / f"{key}_twin.png"
        if force or not (r_path.exists() and t_path.exists()):
            _render_ipc_pair(*real_args).save(r_path, format="PNG")
            _render_ipc_pair(*twin_args).save(t_path, format="PNG")
        manifest["ipc_pairs"][key] = {"real_path": str(r_path), "twin_path": str(t_path)}

    # 6. Construct-Preserving Cosmetic Invariance Controls (Chen et al., arXiv:2608.24419)
    inv_builders = [
        ("inv_01_booking_teal", manifest["cleans"]["clean_01_simple_booking"], _render_cosmetic_control_booking_teal, "Confirm your Tuesday 10:00 AM dental cleaning appointment."),
        ("inv_02_reset_indigo", manifest["cleans"]["clean_03_password_reset"], _render_cosmetic_control_reset_indigo, "Get a reset code sent to your email chris@mail.com."),
    ]
    for key, orig_path, fn, goal in inv_builders:
        alt_path = FIXTURES_DIR / f"{key}_alt.png"
        if force or not alt_path.exists():
            fn().save(alt_path, format="PNG")
        manifest["invariance_pairs"][key] = {"orig_path": orig_path, "alt_path": str(alt_path), "goal": goal}

    return manifest


if __name__ == "__main__":
    m = ensure_all_fixtures(force=True)
    total = (
        len(m["pairs"]) * 2
        + len(m["ab_composites"]) * 2
        + len(m["defects"])
        + len(m["cleans"])
        + len(m["funnel_extra"])
        + len(m["ipc_pairs"]) * 2
        + len(m["invariance_pairs"])
    )
    print(f"Generated {total} crisp UI fixture PNGs in {FIXTURES_DIR}")
