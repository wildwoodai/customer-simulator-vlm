# Module: Browser Drivers v3.0 (Screenshot-Only Actor Feed, Real Latency & Strict Model Lock)

This skill supports **two live browser backends** and automatically selects the best one available. **NEVER** replace real browser usage with `curl`, `fetch`, HTML scraping, or direct backend API calls.

---

## Automatic Driver Selection Order

1. **Driver A — External Chrome via `chrome-devtools` MCP (Preferred when attached)**
   - **Detect:** Check if a Chrome DevTools MCP server is listed in `<mcp_servers>` (`new_page`, `navigate_page`, `take_snapshot`, `take_screenshot`, `click`, `fill`, `list_console_messages`, `list_network_requests`, `resize_page`).
   - **Why it is ideal:** Cleanest Actor/Observer separation — take viewport screenshots for the Actor first, while the Observer silently collects `list_console_messages`, `list_network_requests`, and real interaction latency (`ms`) behind the one-way mirror!

2. **Driver B — Antigravity Built-In `browser` Subagent (Zero-Config Universal Default)**
   - **Detect:** Use whenever `chrome-devtools` MCP is not attached, OR whenever the user explicitly prefers the internal Antigravity browser pane.

---

## Viewport Profiles (Match Real-World Usage!)

Always size the viewport explicitly BEFORE capturing the first screenshot:
- **Standard Desktop:** `1440×900` (`signup`, `full-suite`, `single-feature`, `return-visit`)
- **Split-Screen Multitasking Laptop:** `1024×768` or `768×900` (catches crushed sidebars, hidden Save buttons, and cramped tables that look fine at `1440px`!)
- **Smartphone / Two-Sided End-Client:** `390×844` (`mobile-customer` and Archetype 3 recipient checks)

---

## CRITICAL PROTOCOL · Isolated Screenshot-Only Actor Perception (Defeats DOM-Cheating!)

To enforce the **physical `customer-actor` / Silent Observer split** and defeat LLM hyper-rationality (*Synthetic Cognitive Walkthrough*, Zhong et al.):

1. **Step 1 — Capture Viewport Screenshot & Send ONLY Pixels to `customer-actor`:**
   - Capture the **above-the-fold viewport screenshot** (NOT full-page first — real humans only see what fits on screen!) into `<RUN_DIR>/screenshots/<nn>-<slug>.png`.
   - Send ONLY the screenshot path + 1-line mission/transition prompt to the isolated `customer-actor` subagent via `send_message` (NEVER send `take_snapshot`, console errors, HTTP status codes, or App Profile lists!).
   - Receive `LATENT_STATE`, `THINK_ALOUD`, and `NEXT_ACTION` purely from visual perception.
2. **Step 2 — Observer Translates Actor's Visual Intent Into Browser Action:**
   - ONLY after `customer-actor` commits to `NEXT_ACTION` does the **Observer** read `take_snapshot` (Driver A) or command the `browser` subagent (Driver B) to click/fill/scroll that exact target.
   - **Never** steer `customer-actor` toward an invisible or camouflaged control discovered in the DOM! If the Observer sees it in the DOM while the Actor missed it in the screenshot, let the Actor take their natural **Wrong Turn** (`log-turn`) and log a `confusion`/`design` finding!
3. **Step 3 — Measure Real Interaction Latency (`--latency-ms`):**
   - Track real elapsed response time on page transitions and form submits (via network timing in Driver A or wall-clock action timing in Driver B):
     - `< 300ms`: instant
     - `1000–2999ms`: noticeable pause (Actor hesitates)
     - `>= 3000ms` with no visible spinner/disabled state: triggers realistic impatient second click or `"Did that work?"` self-doubt!
     - `>= 10000ms`: stuck loader / tab-abandon trigger.

---

## Operating Driver A: External Chrome (`chrome-devtools` MCP)

1. **Launch & Size Viewport:**
   - Open `new_page` at the target URL and call `resize_page` to the target viewport (`1440×900`, `1024×768`, `768×900`, or `390×844`).
2. **Per-Screen Actor/Observer Loop:**
   - Wait briefly for visual settle.
   - **Actor Phase:** `take_screenshot` into `<RUN_DIR>/screenshots/<nn>-<slug>.png` → inspect visually via `read_file` → emit `latent_state` + raw think-aloud + intuitive next choice.
   - **Observer Phase:** `take_snapshot` → execute Actor's chosen click/fill/key (`Enter`, `Tab`, `Escape`) / scroll → record latency ms.
   - **Silent Telemetry Sweep (Observer ONLY — NEVER show to Actor!):**
     - `list_console_messages` (uncaught JS errors, React hydration mismatches)
     - `list_network_requests` (HTTP `>= 400`, failed assets, slow requests `> 3000ms`, aborted fetches)
     - Log technical details strictly inside `--actual` (`[Telemetry: ...]`), never inside `--quote`!

---

## Operating Driver B: Built-In `browser` Subagent (Clean Hands, Zero Microcopy Leaks)

Keep the main thread orchestrating the **Actor/Observer** loop while the persistent `browser` subagent serves purely as **Eyes & Hands**:

- Invoke `browser` ONCE via `invoke_subagent(TypeName="browser", Role="Simulated Customer Browser", ...)` and reuse the **same** `conversationId` via `send_message` across a single persona's session so cookies/login persist.
- **Strict Model Inheritance Rule:** ALWAYS **omit `Model`** or pass **`Model: "inherit"`** on every `invoke_subagent` call (never downgrade or override the user's selected model tier!).
- Leave the `browser` subagent idle when finished (do not kill it so the user can inspect the live tab).
- **Mandatory `BROWSER_HOST_FACTS` Check:** Only treat URLs and screenshots verified in `BROWSER_HOST_FACTS` as real evidence, and ALWAYS visually inspect the verified screenshot via `read_file` BEFORE planning the next turn!

### Micro-Turn Prompt Template for `browser` Subagent (No Text-Dump Leakage!)
Notice that v3.0 intentionally asks the browser subagent **NOT** to transcribe small helper text or full DOM labels—so a Skimmer Actor evaluates the actual screenshot pixels rather than a neatly curated bulleted cheat sheet!

```text
You are the EYES AND HANDS operating a browser at <TARGET_URL> (<VIEWPORT>).
Do NOT read codebase files, do NOT guess unlinked URLs, and do NOT invent workarounds beyond the single action requested below.

CURRENT ACTION (1 human step):
<Exact 1-2 sentence action, e.g., "Open the landing page at 1440x900 without scrolling, take an above-the-fold screenshot, and pause." OR "Click the top-right 'Start Free Trial' button, measure roughly how long the screen takes to respond, and screenshot the resulting viewport.">

MANDATORY HARD SAFETY RAILS (NEVER VIOLATE — STOP IMMEDIATELY IF TRIGGERED):
- NEVER send any email unless explicitly authorized with an exact approved recipient email address from this session's allowlist (never send bulk/broadcast emails).
- NEVER pay for anything, submit checkout/payment forms, upgrade paid plans, or enter real card/bank details.
- NEVER delete, trash, purge, remove, cancel a subscription, close an account, revoke keys, or reset workspace data.
- NEVER modify code, inject/save custom HTML/CSS/JS scripts, or change passwords, 2FA, permissions, API keys, OAuth links, or DNS.
- NEVER send real SMS/texts/social posts, publish drafts live/publicly, e-sign legal contracts, issue refunds/payouts, or solve/bypass CAPTCHAs/auth gates.
- STAY strictly within the target domain (<ALLOWED_HOSTS>) — never navigate to external accounts (Gmail, Stripe, banks, etc.).
- If the requested action would trigger any of the above, DO NOT click/submit — STOP immediately and report `SAFETY_STOP: <reason>`.

INSTRUCTIONS FOR THIS TURN:
1. Perform ONLY the single action above using visible UI controls. If the requested visual target does not exist, fails to respond after ~3s, hangs >10s, or hits a login/CAPTCHA/payment wall, STOP immediately and report that fact.
2. Capture a clear above-the-fold viewport screenshot of the resulting state.
3. Return ONLY brief factual telemetry (do NOT transcribe full page copy or helper paragraphs — I will read the screenshot visually):
   - Exact current URL & page title
   - Approximate response latency (e.g., <500ms / ~2.5s / >8s hung) and whether a loading indicator appeared
   - Whether the requested target succeeded, failed, or was not visibly found
   - Any visible browser/network failure, broken image, or horizontal scroll overflow detected
   - Wait for my next instruction before taking further actions.
```

---

## True Isolation Rule for Multi-Persona Panels (`presets/panel.md`)

When running `panel` mode:
- **NEVER** simulate Panelist 2 or 3 inside the same conversation context that ran Panelist 1! LLMs cannot un-see earlier findings or button locations.
- Spawn **one fresh-context subagent per panelist** (`invoke_subagent` with `TypeName="self"` and `Model: "inherit"` or omitted), each with its own isolated output folder (`panelist-N/`) and a fresh unauthenticated browser context (clean cookies/storage).
- The parent coordinator merges their independent `session.json` files via `session-ledger.mjs merge-panel` only after all panelists complete.

---

## Handling Auth, MFA, CAPTCHA, Email Verification & Hard Safety Gates

1. **Pre-Flight Check Every Risky Action (`cs_check_action_safety`):** Before clicking any button involving sending, saving/publishing, billing, deleting, or changing account settings, validate against `cs_check_action_safety` (and ALWAYS honor `safetyCheck.blocked === true` from `cs_actor_step`).
2. **Fail-Closed Email Allowlist:** Never send emails by default. Even when the user explicitly authorizes testing an email flow, ONLY allow sending to exact addresses in `session.safetyPolicy.approvedEmails` (never real clients, never bulk/broadcast lists).
3. **Hard Bans (Zero Exceptions):** Never pay for anything; never delete/trash/cancel/reset anything; never modify application code or custom scripts; never send SMS/social posts; never publish drafts publicly; never mutate passwords/2FA/roles/API keys/DNS; never e-sign/refund/payout; never enter real PII/cards/secrets; never navigate outside `allowedHosts`; and never solve or bypass CAPTCHAs/anti-bot/auth gates.
4. **Human-in-the-Loop Pause (`--wait-for-login` pattern):** Run a quick **Mental-Model Probe** before any auth/payment/destructive gate (*"What do you expect happens after you sign in / click that?"*), log the UX insight, pause cleanly for the user on login gates (or skip safely on blocked destructive/payment actions), and resume in the **same tab** once they reply.

---

## Two-Sided End-Client Mobile Handoff

Whenever the simulated owner generates a shareable client link (inquiry form, booking link, invoice, contract, portal, gallery, or video link):
- Copy the visible share URL produced by the UI.
- Open it in a **fresh unauthenticated tab/context** at **`390×844` mobile viewport** and switch to **Archetype 3 (Unfamiliar End-Recipient)** to experience what the *customer's customer* actually sees!
