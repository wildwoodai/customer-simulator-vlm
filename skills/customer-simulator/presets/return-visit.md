# Preset: `return-visit` — Day-14 Populated Account & Returning Customer Journey (v3.0)

**Goal:** Simulate a real paying customer coming back **two weeks after initial setup** into a populated workspace (10–50+ existing records, past drafts, active clients, overdue items) — catching the real-world **Day-14 scale, recall, and maintenance friction** that clean Day-1 cold-start tests completely miss!

**Recommended Persona:** **Archetype 1 (`Skimmer`, `patience_budget: 70`)** or **Archetype 2 (`Skeptic`, `patience_budget: 65`)** with **Imperfect Recall** (*they vaguely remember setting things up two weeks ago, NOT exact menu names or tooltips!*).

**Recommended Modules:** All 7 (`persona-engine`, `ux-clarity-audit`, `bug-hunter`, `feature-gap-radar`, `session-recorder`, `browser-drivers`, `plan-handoff`).

---

## Pre-Condition Check
- Run against an account/environment with **populated realistic data** (existing projects/records, drafts, invoices, bookings, or seeded demo data). If the account only has 0–1 items, note that limitation in `CUSTOMER_NOTES.md` and create 3–5 items first (or ask the user if a seeded demo workspace is available).

---

## The 5 Returning-Customer Missions (Run via `start-mission`!)

### Mission 1 · "Find One Specific Thing Among Many" (Scale & Wayfinding)
- **Goal:** Locate one specific past client, overdue invoice, or upcoming item from a populated list without knowing which screen it's buried in.
- **Watch for:** Missing/weak global search, missing filters (unpaid, upcoming, archived), truncated titles, noisy cards, slow list loads (`--latency-ms`), and wrong turns (`log-turn --seq <1-7>`).

### Mission 2 · "Pick Up Where I Left Off Yesterday" (Interrupted Work & Drafts)
- **Goal:** Find a half-finished draft or recently edited item, make a quick edit, get distracted mid-edit (click another nav item or hit Back), and return.
- **Watch for:** Unclear draft vs. sent/published status, vanished edits without an unsaved-changes warning, and **Mental-Model Probe (`MODEL-001`)**: *"Does this app auto-save as I type, or do I lose everything if I click away?"*

### Mission 3 · "Repeat What I Did Last Month" (Recurring Efficiency)
- **Goal:** Create a second similar record/invoice/event/form based on a previous one.
- **Watch for:** Painful manual re-entry, missing Duplicate/Template shortcuts (`GAP`), or improvised copy-paste **workarounds (`HACK`)** across tabs!

### Mission 4 · "Fix Something I Set Up Wrong on Day 1" (Settings & Reversibility)
- **Goal:** Change an onboarding choice made two weeks ago (business name/logo, timezone, notification preference, team permission, or payment/plan detail).
- **Watch for:** Onboarding settings trapped with no visible settings screen, confusing propagation (*"If I update my logo here, does it update existing client links?"* → **Mental-Model Probe `MODEL-002`**), and wrong turns hunting through settings tabs.

### Mission 5 · "Audit Status & Escape Hatch" (Trust & Peace of Mind)
- **Goal:** Verify whether a client actually opened/signed/paid what was sent, check how to export records for an accountant/backup, and locate how to pause or cancel the subscription.
- **Watch for:** Missing activity/view receipts, missing export, buried cancellation controls, or scary destructive actions without confirmation/undo.

---

## Phase 3 & Phase 4 Closure
1. Record `log-turn --seq <1-7>` for every mission and `log-service` for touched surfaces.
2. Answer all **10 canonical Brooke SUS statements (`--sus-items`)** + **Value vs. Hassle** retention verdict (*"After two weeks of real use, would I keep paying or cancel?"*) via `set-scores`.
3. Run `render-report` and `validate` (checking `realismWarnings`!), then transition to **Phase 4 (`modules/plan-handoff.md`)** unless `audit-only` was requested!
