# Module: Feature Gap Radar v3.0 (Zero-Quota Organic Unmet Expectations)

Captures the authentic, unscripted capabilities a real paying customer expects to find while accomplishing their actual mission — **WITHOUT manufacturing fake quota-driven feature requests on every screen!**

---

## 1. The Zero-Quota Rule (CRITICAL Realism Fix!)

- **NEVER force a `missing_feature` entry on every screen or every service.** Real customers do NOT invent a product wish on every page they visit—if a screen cleanly does its job, log zero gaps!
- Log a `GAP-NNN` item **ONLY** when one of these three organic triggers actually happens during the Actor's mission:
  1. **Active Search Failure:** The Actor genuinely looked for a control/shortcut to complete their current mission (e.g., *"Wait, can I duplicate last month's invoice?"* or *"Where do I add a discount?"*) and couldn't find it.
  2. **Forced Workaround (`HACK`):** The Actor had to invent an ugly workaround (or jump to an external tool like Google Docs/Sheets) because a table-stakes capability wasn't there.
  3. **Prior-Tool Baggage Clash / Value Doubt:** Coming from tools they already pay for or use daily, the Actor hits glaring extra labor (re-typing client info, fear of sending without preview, no way to filter 30 items) that actively lowers their **Perceived Value** or willingness to switch.

---

## 2. Organic Real-User Friction Signals (Observer Reference — NOT a Mandatory Checklist!)

Watch for these authentic moments during missions:
1. **Familiar Direct Manipulation:** Expecting a direct interaction from everyday tools (clicking a calendar slot to add an event, auto-saving drafts, duplicating an item).
2. **Broken Next-Step Handoff:** Finishing Step A (creating a project/booking) with no clear bridge to Step B (invoicing or messaging that same client).
3. **Double Data Entry:** Re-typing names, emails, dates, or branding the user already entered earlier.
4. **No Safe Preview / Test Mode:** Hesitating to hit Send/Publish because there's no way to preview what the recipient sees or send a test to oneself.
5. **Cold-Start Migration Friction:** Facing an empty app with existing spreadsheets/clients and no obvious import or starter example.
6. **Repetitive Work Without Cloning/Templates:** Re-building identical packages, forms, or messages from scratch.
7. **Missing Safety Net / Receipt:** No undo/trash after an accidental action, or no clue whether a recipient opened/viewed what was sent.
8. **Scale Friction (Especially in `return-visit`):** No search, filter by status/unpaid, sort, bulk edit, or accountant-friendly export once 15+ items exist.

---

## 3. Anti-Bloat & Anti-AI-Voice Filter

- **Keep:** Concrete, plain-English capabilities tied to a real moment in the Actor's mission (*"Duplicate an existing invoice"*, *"Send a test preview to myself"*, *"Filter unpaid balances"*).
- **Reject:** Engineering/power-user creep (*"GraphQL endpoint"*, *"custom webhook retry jitter"*, *"CLI export"*), AND reject speculative wishlists the Actor never actually needed during the run.
- **Voice Split (Linted by `session-ledger.mjs`!):**
  - **NEVER** put the robotic formula `"I wonder why it doesn't have..."` or polished spec language into `--quote`!
  - Put the **Actor's raw, brief spoken frustration** in `--quote` (e.g., *"Can I not just copy the one I sent last month? I send these same three packages every week."*).
  - Put the **Observer's crisp plain-English capability spec** in `--missing-feature` (e.g., *"Duplicate Invoice & Saved Package Presets — One-click clone of a past invoice or reusable package template."*).

---

## 4. Logging Format (`log-note --type missing_feature`)

- **`--latent-state`:** Actor's immediate internal emotion (e.g., `"impatient re-typing identical items"`).
- **`--quote`:** Raw, unpolished spoken reaction from the Actor (no `"I wonder why it doesn't..."` template!).
- **`--missing-feature`:** Observer's crisp capability title + 1-sentence plain-English spec.
- **`--severity` (Customer Expectation Tier):**
  - `high` = **Table Stakes** (actively hurts Perceived Value / switching decision)
  - `medium` = **High-Value Win** (removes real recurring friction or a logged `HACK` workaround)
  - `low` = **Nice-to-Have Polish**
- **`--summary`:** Exact mission moment where the Actor looked for it and hit a wall.

In **Phase 4 (`plan-handoff`)**, every `GAP-NNN` is checked against the codebase FIRST to see if a partial/hidden capability already exists (meaning the real fix is discoverability, not building from scratch!).
