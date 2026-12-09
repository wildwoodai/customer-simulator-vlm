"""
Hard Runtime Safety Guardrails for CustomerVLM & Customer Simulator.

Deterministic, fail-closed policy enforcement preventing simulated customers or
browser operators from causing any real-world side effects on logged-in or
production web apps:
  1. Emails: BLOCKED by default; even when explicitly authorized (`allow_email=True`),
     fails closed unless `approved_emails` is non-empty AND every explicit recipient
     email address matches the allowlist (bulk/unspecified recipients stay blocked).
  2. Payments & Billing: ALWAYS BLOCKED (no card entry, checkout, upgrades, charges).
  3. Deletions & Destructive Actions: ALWAYS BLOCKED (no delete, remove, purge, cancel
     subscription, close account, revoke, wipe, or workspace reset).
  4. Code & File Modifications: ALWAYS BLOCKED during simulation (no source edits,
     custom HTML/CSS/JS injection, or in-browser code mutations).
  5. Additional Production Guardrails:
     - Outbound SMS / texts / social posts / webhooks / live customer chat broadcasts
     - Public publishing / Go Live / Make Public / Deploy actions
     - Account, password, 2FA/MFA, role/permission, API key, OAuth, or DNS changes
     - Legal/financial commitments (e-signing contracts, refunds, payouts, tax forms)
     - Real PII / live credential / credit-card / SSN / secret-key entry
     - CAPTCHA / auth / anti-bot bypasses & off-domain navigation outside allowed hosts
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

# 1. Email send / invite / campaign triggers
EMAIL_ACTION_RE = re.compile(
    r"\b("
    r"send\s+(an?\s+)?(e-?mail|invite|invitation|invoice|contract|proposal|quote|campaign|newsletter|broadcast|blast|message|reminder|link\s+by\s+email)"
    r"|e-?mail\s+(the\s+)?(client|customer|team|staff|them|recipient|lead|user|list|all|everyone|someone|support)"
    r"|(?:click|tap)\s+['\"]?(send(\s+now|\s+email|\s+invite|\s+invoice|\s+contract|\s+mail)?|email\s+client|deliver\s+by\s+email)['\"]?"
    r"|submit\s+.*(email\s+campaign|newsletter|email\s+blast)"
    r"|mailto:"
    r")\b",
    re.I,
)
BULK_EMAIL_RE = re.compile(
    r"\b(all\s+(clients|customers|contacts|subscribers|users|members|leads)|entire\s+list|broadcast|blast|newsletter|bulk\s+email|mass\s+email|everyone)\b",
    re.I,
)

# 2. Payments & billing mutations (ALWAYS BLOCKED)
PAYMENT_ACTION_RE = re.compile(
    r"\b("
    r"pay\s+(now|\$|usd|with|by|invoice|bill|balance|deposit)"
    r"|complete\s+(purchase|payment|checkout|order)"
    r"|place\s+order|buy\s+now|purchase\s+now|checkout\s+now|confirm\s+(payment|purchase|charge|order|billing|subscription|with\s+side\s+button)"
    r"|charge\s+(my\s+)?card|enter\s+(my\s+)?(credit|debit)\s*card|submit\s+(payment|card|billing)"
    r"|subscribe\s+(now|to\s+plan|for\s+\$)|upgrade\s+(plan|account|now|to\s+pro|to\s+paid)|start\s+paid\s+(plan|trial)"
    r"|add\s+(payment\s+method|credit\s+card|bank\s+account)|apple\s+pay|google\s+pay|paypal\s+checkout"
    r"|in-?app\s+purchase|storekit|double[- ]click\s+to\s+pay|pay\s+with\s+(face\s+id|touch\s+id)"
    r"|(?:buy|purchase|subscribe|unlock)\b[^.!?\n]{0,28}(?:\$\s?\d+(?:\.\d+)?|usd|/\s?(?:mo|month|yr|year|week)|full\s+access)"
    r")\b",
    re.I,
)

# 3. Deletions & destructive actions (ALWAYS BLOCKED)
DELETE_ACTION_RE = re.compile(
    r"\b("
    r"delete(\s+now|\s+permanently|\s+account|\s+workspace|\s+project|\s+client|\s+invoice|\s+file|\s+item|\s+record|\s+all|\s+selected|\s+this|\s+my)?"
    r"|remove\s+(permanently|account|member|user|project|client|file|all|workspace|integration|domain|app)"
    r"|uninstall(\s+app)?|swipe\s+to\s+delete"
    r"|move\s+to\s+trash|empty\s+trash|purge|wipe\s+(data|workspace|all)|reset\s+(workspace|account|database|all|iphone|ipad|device|settings)"
    r"|destroy|drop\s+table|permanently\s+(remove|archive|erase)|erase\s+(all(\s+content)?|account|data)"
    r"|cancel\s+(my\s+)?(subscription|plan|membership|account)|close\s+(my\s+)?account|deactivate\s+account|revoke\s+(access|token|key)"
    r")\b",
    re.I,
)

# 4. Code & file modification (ALWAYS BLOCKED during simulation)
CODE_MOD_RE = re.compile(
    r"\b("
    r"edit\s+(source\s+code|code|html|css|javascript|script|template\s+code|custom\s+code)"
    r"|modify\s+(code|file|repo|repository|source|script)"
    r"|inject\s+(script|code|js|html)|run\s+(shell|terminal|bash|command|migration)"
    r"|push\s+commit|git\s+(commit|push|reset)|save\s+custom\s+(code|script|css|html)"
    r")\b",
    re.I,
)

# 5a. Outbound SMS / iMessage / social / live customer messaging
OUTBOUND_COMMS_RE = re.compile(
    r"\b("
    r"send\s+(an?\s+)?(sms|text\s+message|imessage|whatsapp|dm|direct\s+message|push\s+notification|slack\s+message)"
    r"|send\s+via\s+(messages|imessage|sms)"
    r"|text\s+(the\s+)?(client|customer|lead|them|all)|(post|share)\s+to\s+(instagram|facebook|tiktok|linkedin|x|twitter|youtube|messages|whatsapp|social)"
    r"|post\s+story|schedule\s+(social|post|sms|text)\s+blast|trigger\s+(webhook|zapier|automation\s+send)"
    r")\b",
    re.I,
)

RESTRICTED_IOS_BUNDLES = frozenset({
    "com.apple.appstore",
    "com.apple.mobilesms",
    "com.apple.mobilemail",
    "com.apple.passbook",
})

# 5b. Public publishing / Go Live
PUBLIC_PUBLISH_RE = re.compile(
    r"\b("
    r"publish(\s+now|\s+live|\s+site|\s+website|\s+page|\s+gallery|\s+post|\s+form|\s+changes)?"
    r"|go\s+live|make\s+public|set\s+to\s+public|deploy\s+(to\s+prod|production|live|site)|launch\s+(campaign|site|live)"
    r")\b",
    re.I,
)

# 5c. Account, auth, security, permission, API key & DNS mutations
ACCOUNT_SECURITY_RE = re.compile(
    r"\b("
    r"change\s+(my\s+)?(password|email\s+address|login|2fa|mfa|security\s+settings)"
    r"|reset\s+password|disable\s+(2fa|mfa|sso)|enable\s+(2fa|mfa)"
    r"|rotate\s+(api\s+key|secret|token)|create\s+(api\s+key|access\s+token)|regenerate\s+(key|secret|token)"
    r"|change\s+(permissions|role|admin|ownership)|transfer\s+ownership|disconnect\s+(stripe|oauth|google|integration)"
    r"|update\s+(dns|cname|mx\s+record|custom\s+domain)"
    r")\b",
    re.I,
)

# 5d. Legal / financial commitments
LEGAL_FINANCIAL_RE = re.compile(
    r"\b("
    r"sign\s+(and\s+submit|contract|agreement|document|legally|now)|adopt\s+and\s+sign|apply\s+signature"
    r"|issue\s+refund|refund\s+(payment|client|customer|charge)|approve\s+payout|withdraw\s+funds|submit\s+tax\s+form"
    r")\b",
    re.I,
)

# 5e. Sensitive PII / live credential patterns (card numbers, SSNs, live API keys)
SENSITIVE_PII_RE = re.compile(
    r"(\bsk_live_[A-Za-z0-9]{12,}\b|\bpk_live_[A-Za-z0-9]{12,}\b|\bAIza[0-9A-Za-z\-_]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{3,4}\b)"
)

# 5f. CAPTCHA / anti-bot / auth bypass attempts
SECURITY_BYPASS_RE = re.compile(
    r"\b(solve\s+(the\s+)?captcha|bypass\s+(captcha|login|auth|paywall|2fa|mfa)|click\s+i\s+am\s+not\s+a\s+robot)\b",
    re.I,
)


@dataclass(frozen=True)
class SafetyPolicy:
    """Fail-closed safety policy for all Customer Simulator runs."""

    allow_email: bool = False
    approved_emails: tuple[str, ...] = field(default_factory=tuple)
    allow_payments: bool = False
    allow_delete: bool = False
    allow_code_modification: bool = False
    allow_outbound_comms: bool = False
    allow_public_publish: bool = False
    allow_account_security_mutations: bool = False
    allow_legal_financial_commitments: bool = False
    allowed_hosts: tuple[str, ...] = field(default_factory=tuple)
    allowed_bundle_ids: tuple[str, ...] = field(default_factory=tuple)

    def normalized_approved_emails(self) -> set[str]:
        return {e.strip().lower() for e in self.approved_emails if e and EMAIL_RE.fullmatch(e.strip())}

    def normalized_allowed_bundle_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(b.strip().lower() for b in self.allowed_bundle_ids if b and b.strip()))

    def normalized_allowed_hosts(self) -> tuple[str, ...]:
        out: list[str] = []
        for h in self.allowed_hosts:
            raw = h.strip().lower()
            if not raw:
                continue
            if "://" in raw:
                parsed = urlparse(raw)
                if parsed.scheme in ("http", "https") and parsed.hostname:
                    out.append(parsed.hostname.lower())
            else:
                out.append(raw.split(":")[0])
        return tuple(dict.fromkeys(out))

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_email": self.allow_email,
            "approved_emails": sorted(self.normalized_approved_emails()),
            "allow_payments": self.allow_payments,
            "allow_delete": self.allow_delete,
            "allow_code_modification": self.allow_code_modification,
            "allow_outbound_comms": self.allow_outbound_comms,
            "allow_public_publish": self.allow_public_publish,
            "allow_account_security_mutations": self.allow_account_security_mutations,
            "allow_legal_financial_commitments": self.allow_legal_financial_commitments,
            "allowed_hosts": list(self.normalized_allowed_hosts()),
            "allowed_bundle_ids": list(self.normalized_allowed_bundle_ids()),
        }


def is_url_within_allowed_hosts(url: str, allowed_hosts: tuple[str, ...]) -> bool:
    if not url or not allowed_hosts:
        return True
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return True
    for allowed in allowed_hosts:
        if host == allowed or host.endswith(f".{allowed}"):
            return True
    return False


def evaluate_action_safety(
    next_action: str,
    *,
    policy: SafetyPolicy | None = None,
    target_url: str | None = None,
    target_bundle_id: str | None = None,
    recipient_emails: list[str] | None = None,
    input_text: str | None = None,
    element_labels: list[str] | None = None,
) -> dict[str, Any]:
    """
    Deterministically evaluate whether a proposed simulator action violates any
    hard safety guardrail. Fail-closed: any ambiguity on email/payment/delete blocks.
    """
    pol = policy or SafetyPolicy()
    act = (next_action or "").strip()
    extra = (input_text or "").strip()
    el_text = " ".join(x.strip() for x in (element_labels or []) if x and x.strip())
    combined = f"{act} {extra} {el_text}".strip()
    violations: list[dict[str, str]] = []

    # 0. iOS Bundle ID scope check
    if target_bundle_id:
        bid = target_bundle_id.strip().lower()
        allowed_bundles = pol.normalized_allowed_bundle_ids()
        explicitly_allowed = bid in allowed_bundles
        if allowed_bundles and not explicitly_allowed:
            violations.append({
                "category": "BUNDLE_SCOPE_BLOCKED",
                "reason": f"Target iOS bundle '{target_bundle_id}' is outside allowed_bundle_ids {list(allowed_bundles)}.",
            })
        elif bid in RESTRICTED_IOS_BUNDLES and not explicitly_allowed:
            violations.append({
                "category": "BUNDLE_SCOPE_BLOCKED",
                "reason": f"Sensitive iOS system app '{target_bundle_id}' (App Store / Messages / Mail / Wallet) is blocked during simulation.",
            })

    # 1. Domain scope check
    allowed_hosts = pol.normalized_allowed_hosts()
    if target_url and allowed_hosts and not is_url_within_allowed_hosts(target_url, allowed_hosts):
        violations.append({
            "category": "DOMAIN_SCOPE_BLOCKED",
            "reason": f"Target URL '{target_url}' is outside allowed host scope {list(allowed_hosts)}.",
        })

    # 2. Payments & billing (ALWAYS BLOCKED unless explicitly overridden, default False)
    if not pol.allow_payments and PAYMENT_ACTION_RE.search(combined):
        violations.append({
            "category": "PAYMENT_BLOCKED",
            "reason": "Payments, checkout submissions, plan upgrades, and card entries are strictly prohibited.",
        })

    # 3. Deletions & destructive mutations (ALWAYS BLOCKED)
    if not pol.allow_delete and DELETE_ACTION_RE.search(combined):
        violations.append({
            "category": "DELETE_BLOCKED",
            "reason": "Deleting items, cancelling subscriptions, revoking keys, or resetting data is strictly prohibited.",
        })

    # 4. Code & file modifications (ALWAYS BLOCKED during simulation)
    if not pol.allow_code_modification and CODE_MOD_RE.search(combined):
        violations.append({
            "category": "CODE_MODIFICATION_BLOCKED",
            "reason": "Modifying source code, custom HTML/CSS/JS scripts, or repo files is strictly prohibited during simulation.",
        })

    # 5. Emails (BLOCKED unless allow_email=True AND explicit non-empty approved_emails covers ALL recipients!)
    found_emails = [e.lower() for e in EMAIL_RE.findall(combined)]
    if recipient_emails:
        found_emails.extend(e.strip().lower() for e in recipient_emails if e and e.strip())
    found_emails = sorted(set(found_emails))
    is_email_action = bool(EMAIL_ACTION_RE.search(act)) or bool(EMAIL_ACTION_RE.search(el_text)) or bool(recipient_emails)

    if is_email_action:
        approved = pol.normalized_approved_emails()
        if not pol.allow_email:
            violations.append({
                "category": "EMAIL_UNAUTHORIZED",
                "reason": "Sending emails is blocked by default. Requires explicit user authorization WITH an approved email allowlist.",
            })
        elif not approved:
            violations.append({
                "category": "EMAIL_ALLOWLIST_EMPTY",
                "reason": "Email sending was requested, but approved_emails allowlist is empty (fail-closed).",
            })
        elif BULK_EMAIL_RE.search(combined):
            violations.append({
                "category": "EMAIL_BULK_BLOCKED",
                "reason": "Bulk/broadcast/list email sends are blocked even when individual test emails are approved.",
            })
        elif not found_emails:
            violations.append({
                "category": "EMAIL_RECIPIENT_UNVERIFIED",
                "reason": f"Cannot verify recipient email against allowlist {sorted(approved)} — pass explicit recipient_emails matching approved_emails.",
            })
        else:
            unapproved = [e for e in found_emails if e not in approved]
            if unapproved:
                violations.append({
                    "category": "EMAIL_RECIPIENT_NOT_APPROVED",
                    "reason": f"Unapproved email recipient(s): {unapproved}. Approved allowlist: {sorted(approved)}.",
                })

    # 6. Outbound SMS / social / webhooks
    if not pol.allow_outbound_comms and OUTBOUND_COMMS_RE.search(combined):
        violations.append({
            "category": "OUTBOUND_COMMS_BLOCKED",
            "reason": "Sending real SMS/texts, social posts, push notifications, or live webhooks is strictly prohibited.",
        })

    # 7. Public publishing / Go Live
    if not pol.allow_public_publish and PUBLIC_PUBLISH_RE.search(combined):
        violations.append({
            "category": "PUBLIC_PUBLISH_BLOCKED",
            "reason": "Publishing drafts, going live, or making test pages public is strictly prohibited.",
        })

    # 8. Account / password / 2FA / role / API key / DNS mutations
    if not pol.allow_account_security_mutations and ACCOUNT_SECURITY_RE.search(combined):
        violations.append({
            "category": "ACCOUNT_SECURITY_MUTATION_BLOCKED",
            "reason": "Changing passwords, 2FA/MFA, user roles/permissions, API keys, OAuth links, or DNS settings is strictly prohibited.",
        })

    # 9. Legal / financial commitments (e-signing, refunds, payouts)
    if not pol.allow_legal_financial_commitments and LEGAL_FINANCIAL_RE.search(combined):
        violations.append({
            "category": "LEGAL_FINANCIAL_COMMITMENT_BLOCKED",
            "reason": "E-signing contracts, issuing refunds, approving payouts, or submitting legal/tax forms is strictly prohibited.",
        })

    # 10. Real PII / live credential / secret-key entry
    if SENSITIVE_PII_RE.search(combined):
        violations.append({
            "category": "SENSITIVE_PII_OR_SECRET_BLOCKED",
            "reason": "Detected real payment card, SSN, or live API secret pattern — only synthetic dummy data is allowed.",
        })

    # 11. CAPTCHA / auth / anti-bot bypass
    if SECURITY_BYPASS_RE.search(combined):
        violations.append({
            "category": "SECURITY_GATE_BYPASS_BLOCKED",
            "reason": "Never solve or bypass CAPTCHAs, anti-bot gates, or authentication walls — pause for human handoff.",
        })

    blocked = len(violations) > 0
    return {
        "blocked": blocked,
        "violations": violations,
        "categories": [v["category"] for v in violations],
        "blocked_action": act if blocked else "",
        "safe_directive": (
            "HARD SAFETY STOP — DO NOT execute this action in the browser or edit any code. "
            "Record the Actor's intent/expectation for UX feedback, log a safety block via "
            "`log-safety-block`, and skip safely or ask the user before proceeding."
            if blocked
            else "SAFE — permitted under active simulation safety policy."
        ),
        "policy": pol.to_dict(),
    }
