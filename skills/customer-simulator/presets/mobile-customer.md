# Preset: `mobile-customer` — On-the-Go Phone (`390×844`) & Split-Screen Laptop (`768×900`) Journey (v3.0)

**Goal:** Simulate a hurried, non-technical customer using the web app **on a smartphone (`390×844`)** OR **in a half-screen laptop multitasking window (`768×900` / `1024×768`)** beside email/calendar — catching real-world responsive pain points that look totally fine on a `1440×900` monitor.

**Recommended Persona:** **Archetype 4 (`Impatient Mobile / Split-Screen`, `patience_budget: 55`)** or **Archetype 3 (`Unfamiliar End-Recipient`, `patience_budget: 65`)** from [modules/persona-engine.md](../modules/persona-engine.md).

---

## Viewport Setup (Choose One Before First Screenshot!)

- **Phone Mode (Default):** `width: 390, height: 844` — pass `--viewport 390x844` to `session-ledger.mjs init`.
- **Split-Screen Laptop Mode:** `width: 768, height: 900` (or `1024x768`) — pass `--viewport 768x900` to `session-ledger.mjs init`.
- **Driver A (`chrome-devtools` MCP):** Call `resize_page` BEFORE taking the first screenshot.
- **Driver B (`browser` subagent):** Instruct the browser subagent to resize to the exact target dimensions and confirm layout visually in every screenshot.

---

## Real-World On-the-Go Missions (3–5 Quick Missions via `start-mission`)

Run the Actor through either the **Sign-Up flow** OR **3–5 urgent on-the-go missions** (e.g., *check who owes money → check today's schedule → edit a client detail or send a quick link → view a client-facing portal/form → check account/billing*) while the **Observer** watches for:

1. **Horizontal Scroll & Edge Cutoff (`scrollWidth > innerWidth`):** Accidental sideways swipe into blank space; clipped tables, modals, or right-edge buttons.
2. **Thumb-Zone & Tap-Target Pain:** Tiny close `×` icons, crammed action buttons, or checkboxes packed so close a normal thumb hits the wrong item.
3. **Navigation Drawer & Sticky Bar Collisions:**
   - Is the mobile menu easy to spot, open, and close?
   - Does a sticky top bar or floating bottom dock cover primary Save/Submit buttons, modal footers, or final list rows?
4. **Small-Screen Form & Modal Pain:**
   - Do date/time pickers, dropdowns, and multi-column desktop forms collapse cleanly into usable single-column flows?
   - Are modal Save/Cancel buttons trapped off-screen without visible scroll cues?
5. **Scroll Fatigue & Above-the-Fold Burial:** Dense paragraphs or giant banners that force 3–4 swipes before showing the actual button the customer came for!
6. **Organic On-the-Go Gaps & Workarounds:** Only when genuinely blocked mid-mission, log improvised `workaround` (`HACK`) or missing quick-actions (`GAP`, e.g., tap-to-call/copy, quick camera-roll upload, quick status switch).

Record `log-turn --seq <1-7>` after each mission, answer the **10 canonical SUS items (`--sus-items`)** in `set-scores`, render `CUSTOMER_SIMULATION_REPORT.md`, pass `validate` (checking `realismWarnings`), and transition to **Phase 4 (`modules/plan-handoff.md`)** unless `audit-only` was requested.
