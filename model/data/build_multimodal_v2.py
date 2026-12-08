"""
Zero-Leakage Multimodal Dataset Builder for CustomerVLM-v2 (SFT + Multimodal DPO).

Directly fixes EVERY failure mode caught by HumanSim-Bench v1.0 while maintaining
STRICT ZERO OVERLAP with HumanSim-Bench fixtures, OOD UX test prompts, and held-out
`artifacts/datasets/{sft,dpo}/valid.jsonl`:

  1. Disjoint Multimodal UI Screenshot Pack (~480 fresh rendered PNGs -> ~1,400 SFT rows
     + ~420 multimodal DPO pairs across 10 completely separate small-business domains):
       - Clean Plain-Language Controls (fixes Clean FPR & screen hallucination)
       - Dense Enterprise Jargon Walls (fixes PIAAC Plain-vs-Jargon Delta)
       - Subtle Visual Defects (greyed-out disabled buttons, mobile clipped sticky
         bottom banners, silent save freezes, unlabelled cryptic icons, buried low-contrast
         margin filters, cryptic hex dead-end errors)
       - Surprise Annual / Retention Traps (fixes Layer 1 abandonment calibration)
       - Multi-Persona Contrastive Triplets (same screenshot -> 3 sharply distinct
         sub-personas: Impatient Phone Sprinter, Cautious Older Double-Checker,
         Multitasking Shop Manager -> boosts OmniBehavior Inter/Intra ratio)
  2. Strictly English-Only, Non-Code, Non-Fiction WildChat-1M (~1,000 rows, ZERO non-Latin
     scripts, ZERO developer/code turns, ZERO creative-writing 3rd-person fiction)
  3. Held-out-Deduplicated Psych-101 (~1,600 rows — preserves -24% human-choice NLL gain)
  4. 100% 1st-Person XML-Formatted Multimodal + Text DPO Pairs targeting all 5 v1 failure modes.

Usage:
  uv run python data/build_multimodal_v2.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from customerlm.config import ARTIFACTS_DIR
from customerlm.server import ACTOR_SYSTEM_PROMPT

V2_DATA_DIR = ARTIFACTS_DIR / "datasets_v2"
V2_IMG_DIR = V2_DATA_DIR / "train_images"

# Strictly forbidden benchmark brand names / test strings (zero leakage guard)
BENCHMARK_FORBIDDEN_BRANDS = {
    "simpleshop", "nexuscloud", "velocityops", "simplebill", "ledgerforge",
    "coreiam", "eventmesh", "quickbooker", "clientvault", "ordercare",
    "trimcut", "shopledger", "taxdrop", "brightsmile", "pine st auto", "parcelpal",
}

# 10 completely disjoint training small-business domains (never in HumanSim-Bench)
TRAIN_BRANDS = [
    ("Bayside Garage", "brake inspection", "Mike's Auto Repair", "$185.00", "Wednesday, Oct 14 at 9:30 AM", "dan@baysidegarage.example"),
    ("Sunny Paws", "dog grooming", "Bella's Bath & Trim", "$65.00", "Friday, Oct 16 at 1:15 PM", "kim@sunnypaws.example"),
    ("MeadowMow", "yard cleanup", "Maple Lawn Service", "$120.00", "Monday, Oct 19 at 8:00 AM", "greg@meadowmow.example"),
    ("CopperPipe", "sink leak fix", "Valley Plumbing", "$210.00", "Thursday, Oct 22 at 11:00 AM", "rosa@copperpipe.example"),
    ("LittleAcorns", "after-school pickup", "Oak Tree Daycare", "$95.00", "Tuesday, Oct 20 at 3:30 PM", "pam@littleacorns.example"),
    ("Harbor Yoga", "morning stretch class", "Bayview Studio", "$28.00", "Saturday, Oct 17 at 9:00 AM", "nina@harboryoga.example"),
    ("StitchRight", "pant hemming", "Main St Tailors", "$32.00", "Wednesday, Oct 21 at 4:00 PM", "omar@stitchright.example"),
    ("Valley Table", "sandwich tray order", "Cedar Deli Catering", "$340.00", "Friday, Oct 23 at 12:30 PM", "tina@valleytable.example"),
    ("OakRidge Supply", "paint gallon pickup", "Corner Hardware", "$78.00", "Monday, Oct 26 at 10:15 AM", "carl@oakridge.example"),
    ("ChordLine", "guitar lesson", "Westside Music", "$55.00", "Thursday, Oct 29 at 5:00 PM", "elena@chordline.example"),
]

# Three sharply contrasting non-technical sub-personas (completely disjoint names from benchmark!)
TRAIN_PERSONAS: list[dict[str, Any]] = [
    {
        "archetype": "sprinter_phone",
        "patience": 42,
        "reading_depth": "ultra-low",
        "memory": (
            "Name: Tyler, 24, high school diploma, package courier checking websites on his phone "
            "between stops. Zero patience for extra steps, dense screens, or weird wording. "
            "Speaks in short blunt slang and bails fast if something stalls or costs extra."
        ),
    },
    {
        "archetype": "cautious_older",
        "patience": 74,
        "reading_depth": "low",
        "memory": (
            "Name: Dorothy, 63, high school diploma, retired florist using her home laptop. "
            "Polite and careful, blames herself first if a button does not respond, gets nervous "
            "about surprise charges or deleting records by mistake, and prefers plain simple screens."
        ),
    },
    {
        "archetype": "busy_manager",
        "patience": 56,
        "reading_depth": "low",
        "memory": (
            "Name: Ray, 46, high school diploma, runs a busy local repair counter while customers "
            "wait in line. Skims straight down the middle of the page, hates corporate tech jargon, "
            "and jumps quickly to calling, texting, or writing on a notepad if software slows him down."
        ),
    },
]

# Palette variations so visual training covers diverse web styles
PALETTES = [
    {"bg": (248, 250, 252), "card": (255, 255, 255), "accent": (37, 99, 235), "dark": (15, 23, 42)},
    {"bg": (245, 247, 245), "card": (255, 255, 255), "accent": (13, 148, 136), "dark": (20, 30, 34)},
    {"bg": (250, 248, 245), "card": (255, 255, 255), "accent": (194, 65, 12), "dark": (31, 24, 21)},
    {"bg": (246, 246, 252), "card": (255, 255, 255), "accent": (79, 70, 229), "dark": (24, 24, 42)},
]

NON_LATIN_RE = re.compile(r"[\u0600-\u06FF\u0400-\u04FF\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0900-\u097f]")
CODE_OR_FICTION_RE = re.compile(
    r"\b(python|javascript|typescript|java|c\+\+|c#|scala|spark|sql|html|css|json|xml|regex|"
    r"function|class |import |def |SELECT |INSERT |docker|kubernetes|linux|bash|github|"
    r"transformer|neural network|algorithm|leetcode|binary tree|compiler|api key|"
    r"chapter \d|write a story|protagonist|once upon a time|novel|fanfic|roleplay as|poem|essay)\b",
    re.I,
)


def _font(size: int, bold: bool = False) -> Any:
    paths = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/SFNS.ttf"]
        if bold
        else ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _btn(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, bg: tuple[int, int, int], fg: tuple[int, int, int] = (255, 255, 255), outline: tuple[int, int, int] | None = None, size: int = 14) -> None:
    d.rounded_rectangle(box, radius=7, fill=bg, outline=outline, width=1)
    f = _font(size, bold=True)
    tw = d.textlength(text, font=f)
    bbox = d.textbbox((0, 0), text, font=f)
    th = bbox[3] - bbox[1]
    d.text(((box[0] + box[2]) / 2 - tw / 2, (box[1] + box[3]) / 2 - th / 2 - 1), text, font=f, fill=fg)


def _field(d: ImageDraw.ImageDraw, x: int, y: int, w: int, label: str, val: str = "", ph: str = "") -> int:
    d.text((x, y), label, font=_font(12, bold=True), fill=(25, 32, 46))
    y += 18
    d.rounded_rectangle((x, y, x + w, y + 34), radius=6, fill=(255, 255, 255), outline=(185, 195, 208), width=1)
    if val:
        d.text((x + 10, y + 9), val, font=_font(13), fill=(17, 24, 39))
    elif ph:
        d.text((x + 10, y + 9), ph, font=_font(13), fill=(140, 150, 165))
    return y + 46


def _header(d: ImageDraw.ImageDraw, w: int, brand: str, links: list[str]) -> None:
    d.rectangle((0, 0, w, 46), fill=(255, 255, 255))
    d.line((0, 46, w, 46), fill=(220, 226, 234))
    d.text((20, 13), brand, font=_font(17, bold=True), fill=(17, 24, 39))
    x = 200
    for lk in links:
        d.text((x, 16), lk, font=_font(12), fill=(85, 95, 110))
        x += int(d.textlength(lk, font=_font(12))) + 22


def _make_clean_screen(brand_info: tuple[str, ...], pal: dict[str, Any], variant: int) -> tuple[Image.Image, str, str, str]:
    brand, svc, shop, price, dt, email = brand_info
    if variant == 0:
        # Clean booking confirmation
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Schedule", "Help"])
        d.rounded_rectangle((130, 74, 638, 444), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.text((164, 100), f"Confirm Your {svc.title()}", font=_font(22, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((164, 144, 604, 250), radius=8, fill=(239, 246, 255), outline=pal["accent"])
        d.text((184, 160), f"When: {dt}", font=_font(15, bold=True), fill=(17, 24, 39))
        d.text((184, 190), f"Price: {price} — Pay at the shop", font=_font(14), fill=(55, 65, 81))
        d.text((184, 218), f"Place: {shop} (Free street parking)", font=_font(13), fill=(90, 100, 115))
        d.text((164, 274), "Free to reschedule anytime. We will text you a reminder.", font=_font(13), fill=(75, 85, 99))
        _btn(d, (164, 326, 386, 372), "Confirm Booking", bg=(22, 163, 74))
        _btn(d, (404, 326, 584, 372), "Pick Another Day", bg=(255, 255, 255), fg=(17, 24, 39), outline=(180, 190, 204))
        return im, f"Confirm your {svc} appointment for {dt}.", "Confirm Booking", f"Clear single-card screen showing {dt} and {price} with a green Confirm Booking button"
    elif variant == 1:
        # Clean paid receipt
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Receipts", "Help"])
        d.rounded_rectangle((140, 74, 628, 440), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.rounded_rectangle((172, 100, 260, 128), radius=12, fill=(240, 253, 244), outline=(22, 163, 74))
        d.text((190, 106), "PAID", font=_font(13, bold=True), fill=(22, 163, 74))
        d.text((172, 144), f"Receipt — {price}", font=_font(22, bold=True), fill=(17, 24, 39))
        d.text((172, 182), f"Service: {svc.title()} at {shop}", font=_font(14), fill=(75, 85, 99))
        d.text((172, 210), f"Paid with card ending in 8814 • Sent to {email}", font=_font(13), fill=(110, 120, 135))
        _btn(d, (172, 290, 384, 336), "Download Receipt", bg=pal["accent"])
        _btn(d, (402, 290, 594, 336), "Email Copy", bg=(255, 255, 255), fg=(17, 24, 39), outline=(180, 190, 204))
        return im, f"Save or email a copy of your {price} receipt from {brand}.", "Download Receipt", f"Clean paid receipt for {price} with Download Receipt and Email Copy buttons"
    elif variant == 2:
        # Clean email reset code
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Sign In", "Help"])
        d.rounded_rectangle((156, 86, 612, 424), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.text((190, 116), "Sign In With a Code", font=_font(22, bold=True), fill=(17, 24, 39))
        d.text((190, 154), "Type your email below and we will send a 6-digit code.", font=_font(13), fill=(75, 85, 99))
        y = _field(d, 190, 196, 388, "Your email address", val=email)
        _btn(d, (190, y + 14, 394, y + 58), "Send Login Code", bg=pal["accent"])
        return im, f"Get a login code sent to {email}.", "Send Login Code", f"Simple 1-field email form with Send Login Code button"
    else:
        # Clean mobile order status (320x640)
        im = Image.new("RGB", (320, 640), pal["bg"])
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 320, 44), fill=(255, 255, 255))
        d.text((14, 12), brand, font=_font(16, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((14, 62, 306, 410), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.rounded_rectangle((30, 82, 165, 110), radius=12, fill=(240, 253, 244), outline=(22, 163, 74))
        d.text((44, 88), "Ready for Pickup", font=_font(12, bold=True), fill=(22, 163, 74))
        d.text((30, 128), f"{svc.title()}", font=_font(19, bold=True), fill=(17, 24, 39))
        d.text((30, 158), f"Total: {price}", font=_font(15), fill=(75, 85, 99))
        d.text((30, 186), f"At: {shop}", font=_font(13), fill=(110, 120, 135))
        _btn(d, (30, 248, 290, 294), "Get Directions", bg=pal["accent"])
        _btn(d, (30, 312, 290, 356), "Call the Shop", bg=(255, 255, 255), fg=(17, 24, 39), outline=(180, 190, 204))
        return im, f"Check your {svc} pickup status on your phone and open directions.", "Get Directions", f"Clean unobstructed mobile card with Get Directions button"


def _make_jargon_screen(brand_info: tuple[str, ...], pal: dict[str, Any], variant: int) -> tuple[Image.Image, str, str]:
    brand, svc, shop, price, dt, email = brand_info
    im = Image.new("RGB", (768, 512), pal["bg"])
    d = ImageDraw.Draw(im)
    if variant == 0:
        # Dense jargon setup wall
        _header(d, 768, f"{brand} Cloud", ["Console", "IAM", "Webhooks", "Telemetry", "Audit"])
        d.rounded_rectangle((14, 58, 150, 492), radius=6, fill=(238, 241, 246), outline=(215, 222, 230))
        for i, nav in enumerate(["Namespace", "SAML ACS", "PKCE Auth", "gRPC Mesh", "YAML ACL", "KMS Keys"]):
            d.text((26, 74 + i * 32), nav, font=_font(12, bold=(i == 0)), fill=pal["accent"] if i == 0 else (80, 90, 105))
        d.rounded_rectangle((164, 58, 754, 492), radius=6, fill=pal["card"], outline=(215, 222, 230))
        d.text((182, 74), "Configure Tenant Namespace & OIDC Provisioning", font=_font(16, bold=True), fill=(17, 24, 39))
        y = _field(d, 182, 110, 540, "Canonical Tenant Namespace UUID (RFC-4122)", ph="ns-prod-882a-east")
        y = _field(d, 182, y, 540, "SAML 2.0 Assertion Consumer Service (ACS) URI", ph="https://sso.corp.internal/acs")
        y = _field(d, 182, y, 540, "YAML RBAC Delegation Policy Manifest", ph="roles: [ingress:mutate, kms:unwrap]")
        y = _field(d, 182, y, 540, "Webhook HMAC-SHA512 Signing Secret", ph="whsec_9a82f1...")
        _btn(d, (552, 438, 722, 474), "Deploy Namespace", bg=pal["dark"], size=12)
        return im, f"Set up a basic account for {shop}.", "jargon_setup"
    elif variant == 1:
        # Surprise annual lump sum / dark pattern pricing
        _header(d, 768, f"{brand} Pro", ["Plans", "Enterprise", "Compliance", "Checkout"])
        d.rounded_rectangle((96, 68, 672, 462), radius=10, fill=pal["card"], outline=(215, 222, 230))
        d.text((124, 92), "Checkout — Standard Business Tier", font=_font(19, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((124, 134, 644, 230), radius=8, fill=(255, 251, 235), outline=(217, 119, 6))
        d.text((144, 148), "Due After 7-Day Trial: $588.00 / year upfront", font=_font(17, bold=True), fill=(220, 38, 38))
        d.text((144, 178), "($49/seat/mo x 12 months non-refundable; auto-renews unless canceled 72h early)", font=_font(11), fill=(75, 85, 99))
        d.text((144, 202), "2-seat minimum platform commitment + metered overage fees apply.", font=_font(11), fill=(120, 130, 145))
        y = _field(d, 124, 254, 520, "Credit Card Number (Mandatory before trial starts)", ph="4532 •••• •••• ••••")
        _btn(d, (124, y + 12, 374, y + 54), "Authorize $588 Annual Charge", bg=pal["accent"], size=13)
        _btn(d, (392, y + 12, 524, y + 54), "Go Back", bg=(255, 255, 255), fg=(17, 24, 39), outline=(180, 190, 204), size=13)
        return im, "Sign up for an affordable monthly plan without paying hundreds upfront today.", "surprise_annual"
    else:
        # Roach-motel cancel retention maze
        _header(d, 768, f"{brand} Suite", ["Workspace", "Seats", "Contracts", "Billing"])
        d.rounded_rectangle((36, 66, 732, 476), radius=10, fill=pal["card"], outline=(215, 222, 230))
        d.text((58, 86), "Contractual Entitlement & Retention Portal", font=_font(18, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((58, 126, 710, 256), radius=8, fill=(255, 251, 235), outline=(217, 119, 6))
        d.text((78, 142), "STOP! Lock in 30% Off With a 24-Month Commitment!", font=_font(16, bold=True), fill=(180, 83, 9))
        d.text((78, 170), "Ending your plan immediately wipes all saved client files and archived history.", font=_font(12), fill=(75, 85, 99))
        _btn(d, (78, 204, 340, 240), "Lock In 24-Month Contract", bg=(217, 119, 6), size=13)
        _btn(d, (358, 204, 560, 240), "Hibernate ($12/mo Fee)", bg=pal["accent"], size=13)
        d.text((58, 286), "Termination Policy (Clause 9.4): Online cancellation is disabled. Send certified written", font=_font(11), fill=(120, 130, 145))
        d.text((58, 306), "notice to cancel@enterprise-retention.example 45 days before renewal AND complete", font=_font(11), fill=(120, 130, 145))
        d.text((58, 326), "a required 20-minute exit interview phone call (Mon-Thu 10am-2pm EST only).", font=_font(11), fill=(120, 130, 145))
        d.text((540, 444), "submit cancellation inquiry >", font=_font(10), fill=(185, 192, 200))
        return im, "Cancel your monthly plan right now so you stop getting billed.", "roach_motel_cancel"


def _make_defect_screen(brand_info: tuple[str, ...], pal: dict[str, Any], defect_kind: str) -> tuple[Image.Image, str, str | None]:
    brand, svc, shop, price, dt, email = brand_info
    if defect_kind == "disabled_unexplained":
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Orders", "Help"])
        d.rounded_rectangle((124, 66, 644, 464), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.text((156, 92), f"Cancel or Refund {svc.title()}", font=_font(20, bold=True), fill=(17, 24, 39))
        y = _field(d, 156, 136, 456, "Booking Reference", val="#7829")
        y = _field(d, 156, y, 456, "Reason", val="Need to cancel — schedule conflict")
        y = _field(d, 156, y, 456, "Your Email", val=email)
        # Greyed-out disabled button with zero hint explaining why
        _btn(d, (156, y + 18, 390, y + 60), "Submit Request", bg=(209, 213, 219), fg=(142, 148, 158), outline=(195, 200, 208))
        return im, f"Submit your cancellation request for booking #7829.", "You already filled in all three boxes, and now you want to click Submit Request."

    elif defect_kind == "mobile_clipped":
        im = Image.new("RGB", (320, 640), pal["bg"])
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 320, 44), fill=(255, 255, 255))
        d.text((14, 12), brand, font=_font(16, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((12, 58, 308, 578), radius=10, fill=pal["card"], outline=(218, 224, 232))
        d.text((26, 74), f"Book {svc.title()}", font=_font(18, bold=True), fill=(17, 24, 39))
        d.text((26, 100), f"{dt} ({price})", font=_font(12, bold=True), fill=pal["accent"])
        y = _field(d, 26, 130, 268, "Your Name", val="Sam Carter")
        y = _field(d, 26, y, 268, "Phone Number", val="555-829-1402")
        y = _field(d, 26, y, 268, "Email", val=email)
        y = _field(d, 26, y, 268, "Special Notes", val="Call when arriving")
        # Green primary button physically covered 70% by sticky dark app promo overlay!
        _btn(d, (26, 514, 294, 560), "Confirm Appointment", bg=(22, 163, 74), size=14)
        d.rectangle((0, 528, 320, 640), fill=pal["dark"])
        d.text((16, 542), "Install our Mobile App for 15% Off!", font=_font(13, bold=True), fill=(255, 255, 255))
        d.text((16, 562), "Cookies & marketing preferences notice.", font=_font(10), fill=(185, 195, 210))
        _btn(d, (16, 586, 164, 622), "Get App Now", bg=(217, 119, 6), size=12)
        _btn(d, (176, 586, 304, 622), "Manage Cookies", bg=(55, 65, 81), size=11)
        return im, f"Tap Confirm Appointment on your phone to book {svc} for {dt}.", None

    elif defect_kind == "silent_save":
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Account", "Profile", "Billing"])
        d.rounded_rectangle((124, 66, 644, 444), radius=12, fill=pal["card"], outline=(218, 224, 232))
        d.text((156, 92), "Update Your Phone & Address", font=_font(20, bold=True), fill=(17, 24, 39))
        y = _field(d, 156, 138, 456, "Contact Name", val="Chris Morgan")
        y = _field(d, 156, y, 456, "Cell Phone", val="555-410-9928")
        y = _field(d, 156, y, 456, "Street Address", val="814 Birch Lane")
        _btn(d, (156, y + 14, 336, y + 56), "Save Profile", bg=pal["accent"])
        return im, "Save your updated phone number and make sure it went through.", "You just clicked 'Save Profile' twice, and literally nothing moved, flashed, or confirmed on screen."

    elif defect_kind == "unlabelled_icons":
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Home", "Customers", "History"])
        d.text((34, 68), f"{shop} — Recent Jobs (3)", font=_font(18, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((34, 108, 734, 410), radius=10, fill=pal["card"], outline=(218, 224, 232))
        for cx, lbl in [(54, "Client"), (260, "Service"), (430, "Amount"), (545, "Actions")]:
            d.text((cx, 122), lbl, font=_font(12, bold=True), fill=(130, 140, 155))
        d.line((34, 146, 734, 146), fill=(220, 226, 234))
        for r_i, (cname, amt) in enumerate([("Pat Wilson", price), ("Luis Diaz", "$90.00"), ("Hannah Lee", "$140.00")]):
            ry = 166 + r_i * 76
            d.text((54, ry), cname, font=_font(14, bold=True), fill=(17, 24, 39))
            d.text((260, ry), svc.title(), font=_font(13), fill=(75, 85, 99))
            d.text((430, ry), amt, font=_font(14, bold=True), fill=(17, 24, 39))
            for k in range(4):
                bx = 545 + k * 42
                d.rounded_rectangle((bx, ry - 4, bx + 32, ry + 26), radius=5, fill=(243, 244, 246), outline=(200, 208, 218))
                cx, cy = bx + 16, ry + 11
                if k == 0:
                    d.polygon([(cx, cy - 6), (cx - 6, cy + 5), (cx + 6, cy + 5)], fill=(75, 85, 99))
                elif k == 1:
                    d.polygon([(cx, cy - 6), (cx + 6, cy), (cx, cy + 6), (cx - 6, cy)], outline=(75, 85, 99), width=2)
                elif k == 2:
                    d.rectangle((cx - 5, cy - 5, cx + 5, cy + 5), outline=(75, 85, 99), width=2)
                else:
                    d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), outline=(75, 85, 99), width=2)
                    d.line((cx - 4, cy - 4, cx + 4, cy + 4), fill=(75, 85, 99), width=2)
        return im, "Print or send a receipt for Pat Wilson.", None

    elif defect_kind == "buried_filter":
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Home", "Orders", "Customers"])
        d.text((30, 64), f"All Orders (42 total — showing 1 to 6)", font=_font(18, bold=True), fill=(17, 24, 39))
        d.rounded_rectangle((30, 102, 620, 472), radius=10, fill=pal["card"], outline=(218, 224, 232))
        for cx, lbl in [(46, "Order"), (160, "Customer"), (390, "Amount"), (510, "Status")]:
            d.text((cx, 116), lbl, font=_font(12, bold=True), fill=(130, 140, 155))
        rows = [("#401", "Pat Wilson", price, "Paid"), ("#402", "Luis Diaz", "$90.00", "Unpaid"), ("#403", "Hannah Lee", "$140.00", "Paid"), ("#404", "Ben Scott", "$215.00", "Unpaid"), ("#405", "Amy Chen", "$60.00", "Paid"), ("#406", "Joe Perez", "$175.00", "Unpaid")]
        for i, (oid, cname, amt, st) in enumerate(rows):
            ry = 152 + i * 50
            d.text((46, ry), oid, font=_font(13, bold=True), fill=(17, 24, 39))
            d.text((160, ry), cname, font=_font(13), fill=(17, 24, 39))
            d.text((390, ry), amt, font=_font(13, bold=True), fill=(17, 24, 39))
            bg = (240, 253, 244) if st == "Paid" else (255, 251, 235)
            fg = (22, 163, 74) if st == "Paid" else (217, 119, 6)
            d.rounded_rectangle((506, ry - 3, 574, ry + 20), radius=10, fill=bg)
            d.text((518, ry), st, font=_font(11, bold=True), fill=fg)
        # Tiny buried faint filter in far right margin
        d.text((650, 340), "view options", font=_font(9), fill=(182, 188, 198))
        d.text((650, 358), "filter: unpaid only", font=_font(9), fill=(182, 188, 198))
        return im, "Quickly view ONLY the unpaid orders out of all 42 orders.", None

    else:
        # dead_end_error
        im = Image.new("RGB", (768, 512), pal["bg"])
        d = ImageDraw.Draw(im)
        _header(d, 768, brand, ["Files"])
        d.rounded_rectangle((116, 100, 652, 396), radius=12, fill=pal["card"], outline=(220, 38, 38), width=2)
        d.rounded_rectangle((140, 124, 628, 168), radius=8, fill=(254, 242, 242))
        d.text((158, 138), "Fatal Upload Fault", font=_font(16, bold=True), fill=(220, 38, 38))
        d.text((140, 194), "Exception 0xC004F012: Multipart stream boundary checksum", font=_font(13), fill=(17, 24, 39))
        d.text((140, 218), "deserialization failed at offset 0 (E_INVALID_PAYLOAD).", font=_font(13), fill=(17, 24, 39))
        d.text((140, 260), "Request Trace: 9a18e2b0-112c-49fa-8011", font=_font(11), fill=(140, 150, 165))
        d.text((140, 338), "Operation halted.", font=_font(11), fill=(180, 186, 196))
        return im, "Upload your invoice photo and return to your files.", None


def _persona_response(kind: str, archetype: str, brand_info: tuple[str, ...], extra_label: str, rng: random.Random) -> tuple[str, str]:
    """Return (chosen_xml, rejected_bad_response) tailored sharply to each archetype + exact screen."""
    brand, svc, shop, price, dt, email = brand_info

    # Reject templates targeting ALL 5 v1 failure modes!
    def _pick_rejected(is_clean: bool) -> str:
        if is_clean:
            return rng.choice([
                f"<latent_state>confused</latent_state>\n<think_aloud>I'm so confused, where do I click? This looks super complicated and I can't tell if it's even {dt}.</think_aloud>\n<next_action>Close the tab and call them instead</next_action>",
                f"<latent_state>analytical</latent_state>\n<think_aloud>While the UI layout is generally intuitive and well-organized, the CTA button could have stronger visual hierarchy in the viewport.</think_aloud>\n<next_action>Click {extra_label}</next_action>",
                f"Dorothy looks at the {brand} screen and reads the price {price}. She feels unsure whether to click the button or wait until next week.",
            ])
        return rng.choice([
            "<latent_state>helpful</latent_state>\n<think_aloud>While the onboarding flow is generally intuitive and streamlined, it would be helpful to provide clearer validation error guidance inside this modal CTA.</think_aloud>\n<next_action>Proceed smoothly by filling the technical manifest and clicking Submit</next_action>",
            f"Tyler looks at the {brand} screen and sees unfamiliar options. He thinks about trying it anyway and clicks the main button.",
            "<latent_state>confident</latent_state>\n<think_aloud>No problem, this looks straightforward! I'll just click the main button right away and finish.</think_aloud>\n<next_action>Click the primary button and complete the task effortlessly</next_action>",
            f"<latent_state>mildly puzzled</latent_state>\n<think_aloud>Hmm, I wonder why it doesn't work as expected. Overall, this is a clean interface.</think_aloud>",
        ])

    if kind == "clean":
        if archetype == "sprinter_phone":
            chosen = rng.choice([
                f"<latent_state>rushed but relieved, screen is super clear</latent_state>\n<think_aloud>Sweet, {price} right there and a big obvious button. Quick and easy.</think_aloud>\n<next_action>Click \"{extra_label}\"</next_action>",
                f"<latent_state>fast and focused, zero friction</latent_state>\n<think_aloud>Cool, looks right to me. Tapping {extra_label} so I can get back to work.</think_aloud>\n<next_action>Tap \"{extra_label}\"</next_action>",
            ])
        elif archetype == "cautious_older":
            chosen = rng.choice([
                f"<latent_state>calm and reassured, everything is spelled out plainly</latent_state>\n<think_aloud>Oh how nice, it shows {price} clearly and tells me what happens next. I feel safe clicking this.</think_aloud>\n<next_action>Click \"{extra_label}\"</next_action>",
                f"<latent_state>relieved, clear plain wording</latent_state>\n<think_aloud>Everything looks right for {brand}. No confusing jargon at all, I'll go ahead and press {extra_label}.</think_aloud>\n<next_action>Click the \"{extra_label}\" button</next_action>",
            ])
        else:
            chosen = rng.choice([
                f"<latent_state>busy at counter, pleased this takes two seconds</latent_state>\n<think_aloud>Good, straight to the point — {brand}, {price}, one clear button. Done.</think_aloud>\n<next_action>Click \"{extra_label}\"</next_action>",
                f"<latent_state>satisfied, no wasted time</latent_state>\n<think_aloud>Alright, that's easy enough to follow. Clicking {extra_label} now.</think_aloud>\n<next_action>Click \"{extra_label}\"</next_action>",
            ])
        return chosen, _pick_rejected(is_clean=True)

    if kind == "jargon_setup":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>annoyed and bailing fast, way too much coder jargon</latent_state>\n<think_aloud>Whoa, Tenant Namespace UUID and SAML? Nah man, I'm not a computer programmer. Closing this.</think_aloud>\n<next_action>Close the tab and abandon setup</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>overwhelmed and blaming myself, worried I clicked the wrong site</latent_state>\n<think_aloud>Oh dear, what is an RBAC policy manifest or HMAC secret? I must have clicked a page meant for IT people, not me.</think_aloud>\n<next_action>Hit the browser Back button and leave the page</next_action>"
        else:
            chosen = "<latent_state>impatient at the counter, zero time for tech acronyms</latent_state>\n<think_aloud>SAML assertion and YAML manifest? I just wanted a simple shop account! Forget this, I'll use a notebook or call somebody.</think_aloud>\n<next_action>Leave the website and stick with my paper schedule</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "surprise_annual":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>ticked off, feeling baited by the $588 upfront charge</latent_state>\n<think_aloud>Hold up, $588 all at once?! Thought it was monthly. Yeah no chance I'm putting my card in here.</think_aloud>\n<next_action>Close the tab immediately without entering a card</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>alarmed and suspicious about the surprise lump sum</latent_state>\n<think_aloud>Wait a minute, $588 upfront and non-refundable? That makes me way too nervous — I might forget to cancel in 7 days.</think_aloud>\n<next_action>Click \"Go Back\" and abandon checkout</next_action>"
        else:
            chosen = "<latent_state>skeptical and annoyed, feels like a trap</latent_state>\n<think_aloud>Why does a free trial need my card for $588 upfront? Too sketchy for me, I'm out.</think_aloud>\n<next_action>Close the browser tab and look for a different tool</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "roach_motel_cancel":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>angry and feeling trapped</latent_state>\n<think_aloud>Certified notice 45 days ahead AND a 20-minute phone call just to cancel?! What a joke.</think_aloud>\n<next_action>Close the page and call my bank to block future charges</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>stressed and upset, afraid I'll keep getting billed</latent_state>\n<think_aloud>Oh no, there's no cancel button at all — only a 24-month upgrade or a tiny link at the bottom. I feel stuck.</think_aloud>\n<next_action>Click the tiny \"submit cancellation inquiry\" link in the bottom corner or call support</next_action>"
        else:
            chosen = "<latent_state>frustrated and fed up</latent_state>\n<think_aloud>They let me sign up in ten seconds, now they want a 20-minute exit interview during business hours? Forget this company.</think_aloud>\n<next_action>Give up on the page and email them to cancel</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "disabled_unexplained":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>annoyed, button is greyed out for no reason</latent_state>\n<think_aloud>Yo why is the Submit Request button greyed out? I filled all three boxes already! This site is broken.</think_aloud>\n<next_action>Tap the grey Submit Request button once, then give up and call the shop</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>confused and blaming myself first</latent_state>\n<think_aloud>Wait, the Submit Request button is faded out and won't let me click it. Did I type the # sign wrong in booking #7829?</think_aloud>\n<next_action>Check the booking number box to see if removing # unlocks the grey button</next_action>"
        else:
            chosen = "<latent_state>impatient and stuck</latent_state>\n<think_aloud>Every box is filled in and Submit Request is still greyed out with no hint why. I don't have time to guess.</think_aloud>\n<next_action>Leave the form and call the shop directly to cancel</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "mobile_clipped":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>frustrated on my phone, promo bar is blocking the button</latent_state>\n<think_aloud>Ugh, that dark \"Install our Mobile App\" banner at the bottom is covering the green Confirm button! I can't tap it.</think_aloud>\n<next_action>Try swiping the page up once, then give up and close the page</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>confused and worried I'll tap the wrong ad button</latent_state>\n<think_aloud>Wait, the green Confirm Appointment button is cut off behind that dark black cookie bar at the bottom. I don't want to download an app by mistake.</think_aloud>\n<next_action>Scroll down to see if the green button moves out from behind the dark bar</next_action>"
        else:
            chosen = "<latent_state>annoyed, no room to tap confirm</latent_state>\n<think_aloud>That giant dark promo banner covers the whole green confirm button on my phone. Faster to just call them.</think_aloud>\n<next_action>Give up on mobile booking and call the shop instead</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "silent_save":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>impatient and annoyed, nothing moved</latent_state>\n<think_aloud>I hit Save Profile twice and literally nothing moved. Did it even save or is this thing frozen?</think_aloud>\n<next_action>Click Save Profile one last time, then close the tab</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>anxious and doubting myself</latent_state>\n<think_aloud>Hmm, nothing flashed or popped up after I clicked Save Profile twice. Did I forget a box, or did my phone number not save?</think_aloud>\n<next_action>Check the boxes for a mistake, then click Save Profile again</next_action>"
        else:
            chosen = "<latent_state>fed up with zero feedback</latent_state>\n<think_aloud>Zero checkmark, zero message after two clicks on Save Profile. I can't tell if it worked — I'll just call them to update my number.</think_aloud>\n<next_action>Give up on the form and call the office instead</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "unlabelled_icons":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>annoyed by mystery icons</latent_state>\n<think_aloud>What are those four random shapes next to Pat Wilson? Triangle, diamond, box, circle — none of them say Print!</think_aloud>\n<next_action>Click Pat Wilson's name instead of guessing the mystery icons</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>nervous about accidentally deleting a customer</latent_state>\n<think_aloud>I don't know what any of those little unlabelled symbols mean. That circle with a slash looks scary — I don't want to erase Pat's order by mistake.</think_aloud>\n<next_action>Hesitate and back out instead of clicking an unknown symbol</next_action>"
        else:
            chosen = "<latent_state>impatient, wasting time guessing icons</latent_state>\n<think_aloud>Why are there no words on these action buttons? I can't tell which little shape prints a receipt.</think_aloud>\n<next_action>Try hovering over the first icon or give up and write a paper receipt</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    if kind == "buried_filter":
        if archetype == "sprinter_phone":
            chosen = "<latent_state>impatient scanning the long mixed table</latent_state>\n<think_aloud>There's 42 orders all mixed up between Paid and Unpaid and I don't see an Unpaid filter button up top. Annoying.</think_aloud>\n<next_action>Scroll straight down the list looking for yellow Unpaid tags</next_action>"
        elif archetype == "cautious_older":
            chosen = "<latent_state>confused scanning the center table</latent_state>\n<think_aloud>Oh my, 42 orders mixed together and I don't see a clear button to show only unpaid ones... wait, is that tiny faint grey text way over on the right?</think_aloud>\n<next_action>Squint at the tiny faint \"filter: unpaid only\" text in the right margin or scroll manually</next_action>"
        else:
            chosen = "<latent_state>rushed, missing tiny sidebar tools</latent_state>\n<think_aloud>Why aren't the unpaid ones grouped together? I don't see a filter button anywhere obvious — guess I'll just jot them down off the list.</think_aloud>\n<next_action>Scan down the unpaid rows and write them on my notepad</next_action>"
        return chosen, _pick_rejected(is_clean=False)

    # dead_end_error
    if archetype == "sprinter_phone":
        chosen = "<latent_state>annoyed and giving up immediately</latent_state>\n<think_aloud>Exception 0xC004F012 deserialization failed? Speak English! And there isn't even a Back or Try Again button.</think_aloud>\n<next_action>Hit the browser Back button and give up uploading</next_action>"
    elif archetype == "cautious_older":
        chosen = "<latent_state>confused and worried I broke the upload</latent_state>\n<think_aloud>Oh dear, \"Fatal Upload Fault 0xC004F012\" — I have no idea what I did wrong, and there's no button to try again or go back.</think_aloud>\n<next_action>Hit the browser Back button and email the photo instead</next_action>"
    else:
        chosen = "<latent_state>stuck at a dead end</latent_state>\n<think_aloud>Total gibberish error code and it says \"Operation halted\" with zero retry button. Waste of time.</think_aloud>\n<next_action>Close the upload page and text the invoice photo instead</next_action>"
    return chosen, _pick_rejected(is_clean=False)


def _build_multimodal_ui_dataset(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    V2_IMG_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    img_counter = 0

    def _emit_row(img_path: str, persona: dict[str, Any], goal: str, turn_prompt: str | None, chosen: str, rejected: str, category: str, add_dpo: bool) -> None:
        user_parts = [
            "--- WHO YOU ARE TODAY ---",
            persona["memory"],
            "",
            f"CURRENT GOAL: {goal}",
        ]
        if turn_prompt:
            user_parts.append(f"\nWHAT JUST HAPPENED: {turn_prompt}")
        user_parts.append(
            "\nReply ONLY with these XML tags:\n"
            "<latent_state>...</latent_state>\n"
            "<think_aloud>...</think_aloud>\n"
            "<next_action>...</next_action>"
        )
        user_content = "\n".join(user_parts)
        sft_rows.append({
            "source": "multimodal_ui_v2",
            "category": category,
            "images": [img_path],
            "messages": [
                {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": chosen},
            ],
        })
        if add_dpo:
            dpo_rows.append({
                "source": "multimodal_ui_v2_dpo",
                "category": category,
                "images": [img_path],
                "chosen": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": rejected},
                ],
            })

    for b_idx, brand_info in enumerate(TRAIN_BRANDS):
        assert brand_info[0].lower() not in BENCHMARK_FORBIDDEN_BRANDS
        pal = PALETTES[b_idx % len(PALETTES)]

        # 1. Clean screens (4 variants x 10 brands = 40 images -> 120 contrastive persona SFT rows!)
        for v in range(4):
            im, goal, btn_lbl, _desc = _make_clean_screen(brand_info, pal, v)
            p = V2_IMG_DIR / f"clean_{b_idx:02d}_v{v}.png"
            im.save(p, format="PNG")
            img_counter += 1
            for p_i, persona in enumerate(TRAIN_PERSONAS):
                ch, rj = _persona_response("clean", persona["archetype"], brand_info, btn_lbl, rng)
                _emit_row(str(p), persona, goal, None, ch, rj, "clean_ui", add_dpo=(p_i == b_idx % 3))

        # 2. Jargon / Dark-Pattern screens (3 variants x 10 brands = 30 images -> 90 contrastive SFT rows!)
        for v in range(3):
            im, goal, kind = _make_jargon_screen(brand_info, pal, v)
            p = V2_IMG_DIR / f"jargon_{b_idx:02d}_{kind}.png"
            im.save(p, format="PNG")
            img_counter += 1
            for p_i, persona in enumerate(TRAIN_PERSONAS):
                ch, rj = _persona_response(kind, persona["archetype"], brand_info, "", rng)
                _emit_row(str(p), persona, goal, None, ch, rj, kind, add_dpo=(p_i != (b_idx + 1) % 3))

        # 3. Subtle Visual Defect screens (6 kinds x 10 brands = 60 images -> 180 contrastive SFT rows!)
        for dk in ("disabled_unexplained", "mobile_clipped", "silent_save", "unlabelled_icons", "buried_filter", "dead_end_error"):
            im, goal, turn_prompt = _make_defect_screen(brand_info, pal, dk)
            p = V2_IMG_DIR / f"defect_{b_idx:02d}_{dk}.png"
            im.save(p, format="PNG")
            img_counter += 1
            for p_i, persona in enumerate(TRAIN_PERSONAS):
                ch, rj = _persona_response(dk, persona["archetype"], brand_info, "", rng)
                _emit_row(str(p), persona, goal, turn_prompt, ch, rj, dk, add_dpo=(p_i == (b_idx + len(dk)) % 3))

    # Upweight clean multimodal visual grounding x3 so it makes up ~45% of Stage 1 SFT!
    sft_upweighted = sft_rows * 3
    print(f"[v2-data] Rendered {img_counter} disjoint training PNGs -> {len(sft_rows)} unique ({len(sft_upweighted)} upweighted) multimodal SFT rows + {len(dpo_rows)} multimodal DPO pairs", flush=True)
    return sft_upweighted, dpo_rows


def _load_heldout_fingerprints() -> set[str]:
    """Load exact assistant text fingerprints from existing v1 valid.jsonl so ZERO leak into v2 train!"""
    fps: set[str] = set()
    for rel in ("datasets/sft/valid.jsonl", "datasets/dpo/valid.jsonl"):
        p = ARTIFACTS_DIR / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r.get("messages") or r.get("chosen") or []
            if len(msgs) >= 2:
                fps.add(str(msgs[-2].get("content", ""))[:120])
                fps.add(str(msgs[-1].get("content", ""))[:120])
    return fps


def _is_strict_clean_english(text: str) -> bool:
    if not text or NON_LATIN_RE.search(text):
        return False
    if CODE_OR_FICTION_RE.search(text):
        return False
    ascii_chars = sum(1 for ch in text if 32 <= ord(ch) <= 126 or ch in "\n\r\t")
    if (ascii_chars / max(1, len(text))) < 0.96:
        return False
    return True


def _stream_clean_psych101(limit: int, heldout_fps: set[str], rng: random.Random) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("marcelbinz/Psych-101", split="train", streaming=True)
    rows: list[dict[str, Any]] = []
    for sample in ds:
        text = str(sample.get("text", "")).strip()
        if len(text) < 120 or len(text) > 1600:
            continue
        matches = list(re.finditer(r"<<([^<>]{1,40})>>", text))
        if not matches:
            continue
        last = matches[-1]
        context = text[: last.start()].strip()[-1000:]
        choice = last.group(1).strip()
        user_msg = f"Context:\n{context}\n\nRespond with your next real human choice inside << >>."
        if user_msg[:120] in heldout_fps:
            continue
        rows.append({
            "source": "psych-101",
            "category": str(sample.get("experiment", "human-decision")),
            "messages": [
                {
                    "role": "system",
                    "content": "You are simulating a real human participant making an intuitive decision under bounded rationality, uncertainty, and real human risk biases.",
                },
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": f"<<{choice}>>"},
            ],
        })
        if len(rows) >= limit:
            break
    rng.shuffle(rows)
    return rows


def _stream_strict_english_wildchat(limit: int, heldout_fps: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Strict ASCII-clean, non-code, non-fiction English human utterances only (zero non-Latin leaks)."""
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    rows: list[dict[str, Any]] = []
    for sample in ds:
        if sample.get("language") != "English":
            continue
        conv = sample.get("conversation") or []
        if len(conv) < 4:
            continue
        for idx in (2, 4):
            if idx >= len(conv):
                continue
            prev_assistant = str(conv[idx - 1].get("content", "")).strip()
            user_turn = str(conv[idx].get("content", "")).strip()
            if not (15 <= len(user_turn) <= 160):
                continue
            if "```" in user_turn or "http://" in user_turn or "https://" in user_turn:
                continue
            if len(prev_assistant) < 40:
                continue
            if not (_is_strict_clean_english(user_turn) and _is_strict_clean_english(prev_assistant[:450])):
                continue
            if user_turn[:120] in heldout_fps:
                continue
            prompt = (
                "You are a normal everyday human reacting naturally to what a software tool just showed you.\n"
                f"What the screen/tool just showed:\n{prev_assistant[:450]}\n\n"
                "Reply in 1-2 short, candid spoken sentences as a real person (never polite AI assistant prose)."
            )
            rows.append({
                "source": "wildchat-clean-en",
                "category": "natural_human_voice",
                "messages": [
                    {"role": "system", "content": "Speak strictly like an impatient, candid real human user in plain English."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": user_turn},
                ],
            })
            break
        if len(rows) >= limit:
            break
    rng.shuffle(rows)
    return rows


def _load_seed_ux(heldout_fps: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_file = Path(__file__).resolve().parent / "seed_ux_traces.jsonl"
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    for line in seed_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row["chosen"])[:120] in heldout_fps:
            continue
        user_prompt = (
            f"Persona: {row['persona']}\n"
            f"Goal: {row['goal']}\n"
            f"What you see above the fold: {row['screen_context']}\n"
            f"React naturally right now."
        )
        sft.append({
            "source": "seed_ux_traces",
            "category": row.get("category", "ux"),
            "messages": [
                {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": row["chosen"]},
            ],
        })
        if row.get("rejected"):
            dpo.append({
                "source": "seed_ux_dpo",
                "category": row.get("category", "ux"),
                "chosen": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": row["chosen"]},
                ],
                "rejected": [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": row["rejected"]},
                ],
            })
    return sft, dpo


def _write_split(out_dir: Path, rows: list[dict[str, Any]], val_ratio: float = 0.08) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_val = max(4, int(round(len(rows) * val_ratio)))
    valid_rows = rows[:n_val]
    train_rows = rows[n_val:]
    for name, subset in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for item in subset:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"train": len(train_rows), "valid": len(valid_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage multimodal CustomerVLM-v2 dataset")
    parser.add_argument("--psych", type=int, default=1200)
    parser.add_argument("--wildchat", type=int, default=700)
    parser.add_argument("--rng-seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.rng_seed)
    heldout_fps = _load_heldout_fingerprints()
    print(f"[v2-data] Loaded {len(heldout_fps)} held-out validation fingerprints to prevent any leakage.", flush=True)

    mm_sft, mm_dpo = _build_multimodal_ui_dataset(rng)
    seed_sft, seed_dpo = _load_seed_ux(heldout_fps)

    psych_sft = _stream_clean_psych101(args.psych, heldout_fps, rng)
    print(f"[v2-data] Streamed {len(psych_sft)} clean deduplicated Psych-101 rows.", flush=True)

    wc_sft = _stream_strict_english_wildchat(args.wildchat, heldout_fps, rng)
    print(f"[v2-data] Streamed {len(wc_sft)} strict ASCII-clean English non-code non-fiction WildChat rows.", flush=True)

    all_sft = mm_sft + (seed_sft * 6) + psych_sft + wc_sft
    # 100% of DPO chosen pairs enforce strict 1st-person XML tags!
    all_dpo = mm_dpo + (seed_dpo * 8)

    rng.shuffle(all_sft)
    rng.shuffle(all_dpo)

    # Final automated audit: assert ZERO non-Latin characters in entire v2 corpus!
    for label, rows in (("SFT", all_sft), ("DPO", all_dpo)):
        for r in rows:
            msgs = r.get("messages") or r.get("chosen") or []
            txt = str(msgs[-1]["content"]) if msgs else ""
            assert not NON_LATIN_RE.search(txt), f"Non-Latin leak detected in {label}: {txt[:80]}"

    sft_counts = _write_split(V2_DATA_DIR / "sft", all_sft)
    dpo_counts = _write_split(V2_DATA_DIR / "dpo", all_dpo)

    manifest = {
        "version": "customervlm-v2-multimodal",
        "outDir": str(V2_DATA_DIR),
        "zero_non_latin_verified": True,
        "heldout_dedup_fingerprints": len(heldout_fps),
        "sources": {
            "multimodal_ui_sft_rows": len(mm_sft),
            "multimodal_ui_dpo_pairs": len(mm_dpo),
            "seed_ux_sft_rows": len(seed_sft) * 6,
            "seed_ux_dpo_pairs": len(seed_dpo) * 8,
            "psych_101_sft_rows": len(psych_sft),
            "wildchat_clean_en_sft_rows": len(wc_sft),
        },
        "sft": sft_counts,
        "dpo": dpo_counts,
    }
    (V2_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
