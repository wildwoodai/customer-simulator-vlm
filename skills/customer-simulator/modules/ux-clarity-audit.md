# Module: UX Clarity, Mental Models, Workarounds & Copy Audit v3.0 (Observer-Only Lens)

**ROLE GUARD:** This entire module belongs strictly to the **Silent Observer** behind the one-way mirror. NEVER hand this rubric to the Customer Actor or ask the Actor to critique alignment, categorize UX flaws, or write drop-in copy rewrites! Observe the Actor's raw behavior first, then diagnose behind the mirror.

---

## 1. The 5-Second Above-the-Fold Check (Observer Diagnosing Actor's First Glance)

Immediately after the Actor reacts to a new screen's above-the-fold screenshot:
1. **Orientation:** Did the Actor instantly know where they landed?
2. **Purpose:** Could they tell what this screen is for without reading small paragraphs?
3. **Primary Action Clarity:** Did their eye land on the intended main button, or get pulled toward competing buttons/banners?
4. **Emotional Vibe & Trust:** Did their `latent_state` register calm confidence, hesitation, overwhelm, or skepticism?

---

## 2. The 4-Question Cognitive Walkthrough Failure-Point Check

For every critical action in a mission (*signing up, saving, sending, configuring, sharing*), the **Observer** evaluates all 4 failure points (*Synthetic Cognitive Walkthrough*, Zhong et al.):
1. **Goal Fit:** *Did the Actor naturally want to do this step now, or did the app force a developer-ordered prerequisite?*
2. **Visual Discoverability:** *From the screenshot alone (not DOM!), did the Actor visually spot the right control and recognize it as clickable?*
3. **Label Comprehension:** *Did the exact visible label/icon match the Actor's mental vocabulary — or trigger confusion/jargon?*
4. **Feedback Clarity:** *Within ~1.5 seconds of clicking, did the screen unambiguously confirm what happened and show the next step?*

Whenever **any** answer is "No" or "Unsure", log a `confusion`, `wording`, `design`, `mental_model`, or `workaround` finding!

---

## 3. Mental-Model Comprehension Probes (`mental_model` → `MODEL-NNN`)

Real users' costliest UX failures happen when they **confidently believe the wrong thing**—and never even realize they're confused!

At **2–4 high-stakes moments per session** (pricing/trial terms, Save vs. Auto-Save, Send/Publish actions, permissions/privacy, cancellation/deletion), pause and ask the Actor one natural question:
> *"Before you click / leave this screen — in your own words, what do you think happens next / how much do you think you'll be charged / where did that item go?"*

- Log via `session-ledger.mjs log-note --type mental_model --assumed "<what the Actor believes>"` (leaving `--reality` blank or `"Pending Phase 4 code check"` if not visibly provable on screen).
- **NEVER correct the Actor during Phases 1–3!** Let them act on their actual belief!
- In **Phase 4 (`plan-handoff`)**, diff every `MODEL-NNN` assumption against actual codebase behavior. Any silent mismatch is a high-impact trust or copy defect!

---

## 4. Improvised Human Workarounds (`workaround` → `HACK-NNN`)

When a real user hits a wall or can't find a control, they often **don't file a mental bug report**—they invent a messy workaround to get their job done (*typing a negative line item for a discount, pasting a phone number into a notes field, screenshotting a quote to text it, opening a spreadsheet on the side*).

- Whenever the Actor works around a missing/buried control or broken flow, log `--type workaround` (`HACK-NNN`) and record `--outcome workaround` on `log-turn`!
- Workarounds are pure product-research gold because they prove *both* high user motivation AND a concrete product failure.

---

## 5. Standard Observer Finding Categories

### A. `confusion` — Wayfinding, Flow Friction & Consequence Anxiety (`UX-NNN`)
- Hidden or misplaced controls (always pair with `log-turn` Wrong Turns + post-task `SEQ 1–7`!)
- Ambiguous multi-step flows (unclear if Step 1 saved, unclear if Step 2 is optional)
- Terminology drift across screens (*Projects* vs *Jobs* vs *Clients* vs *Bookings*)
- Empty-state paralysis (blank canvas with no clear first step)
- Consequence anxiety (*"Will clicking this charge my card, delete permanently, or email my client without preview?"*)
- **Self-Blame Traps:** Moments where the Actor blames themselves (*"Maybe I did it wrong?"*) for an app failure or unclear UI — always flag as `high`!

### B. `wording` — Jargon, Vague Labels, Unhelpful Errors & Pricing Ambiguity (`COPY-NNN`)
- **Tech/Insider Jargon:** *slug, tenant, webhook, OAuth, DNS, CNAME, API key, embed script, SHA-256, JSON, payload, token, schema, 404/500, UID, callback URL, boolean*.
- **Vague Verbs:** *Submit, Process, Configure, Manage, Execute, OK* instead of concrete human verbs.
- **Robotic Errors:** *"Request failed"*, *"Invalid input"*, *"Something went wrong"* without saying what to fix.
- **Contradictory Pricing/Trial Copy** or dense paragraphs the Skimmer visibly skipped.
- **Observer Format (`--expected`):** Quote the exact current UI text and provide the **Observer's** plain-English drop-in rewrite inside `--expected` (never put the rewrite in the Actor's `--quote`!).

### C. `design` — Visual Friction Experienced by the Customer (`UI-NNN`)
Only log design issues that **meaningfully affect a real user's perception, trust, or ability to act** (avoid pedantic pixel-policing that normal users never notice!):
- Clutter & cognitive overload blocking eye-line to the main action
- Clipping, overlap & overflow (sticky bars covering Submit buttons, modals cut off on `390×844` or `768×900`, horizontal scrollbars)
- Illegible contrast or tiny tap targets on mobile/split-screen
- False affordances (stats/cards/pills the Actor actually clicked expecting drill-in that turned out inert)
- Unfinished/broken visual cues that hurt trust (raw placeholders, unstyled fallback boxes, crushed columns)

---

## 6. Severity Rubric

| Severity | Meaning for a Real Paying Customer |
|---|---|
| **`blocker`** | Prevents completing a core mission, causes data loss, triggers task abandonment or trust churn (`CHURN-POINT`), or creates a dangerous silent mental-model mismatch (e.g., accidental charge/send). |
| **`high`** | Major confusion, forced workaround (`HACK`), self-blame trap, contradictory pricing/terms, severe overlap/unreadable control, or jargon halting setup. |
| **`medium`** | Noticeable friction, awkward wording, wrong turn required, or visual clutter — customer recovers after pausing. |
| **`low`** | Minor polish flaw or slight micro-copy awkwardness with low behavioral cost. |
