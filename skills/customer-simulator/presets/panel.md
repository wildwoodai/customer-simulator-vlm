# Preset: `panel` — Isolated Multi-Persona Customer Panel (2–3 Fresh-Context Humans, v3.0)

**Goal:** Defeat **synthetic variance collapse** AND **within-thread memory contamination** by spawning **2 to 3 genuinely isolated fresh-context subagents** with sharply contrasting behavioral archetypes across the same JTBD missions, then merging their runs via URL-aware `merge-panel` to expose **Universal Convergence Hotspots** vs. archetype-specific edge cases.

**Recommended Modules:** All 7 (including `session-recorder` `merge-panel` and Phase 4 `plan-handoff`).

---

## Default 3-Persona Panel Roster

Unless the user chooses a custom roster, run these **3 sharply contrasting archetypes** from [modules/persona-engine.md](../modules/persona-engine.md) (adapted to the target app's domain):

| Panelist | Archetype | Viewport | Budget (`Patience / Trust`) | What They Uniquely Catch |
|---|---|---|---|---|
| **Panelist 1** | **Archetype 1 — Busy Practitioner (`Skimmer`)** | Desktop `1440×900` | `70 / 80` | First-impression clarity, jargon, everyday workflow ergonomics, workarounds, Prior-Tool Baggage gaps. |
| **Panelist 2** | **Archetype 2 — Cautious Buyer (`Skeptic`)** | Split-Screen `1024×768` or `1440×900` | `65 / 65` | Pricing contradictions, mental-model traps on billing/permissions/sending, switching-cost skepticism. |
| **Panelist 3** | **Archetype 4 (`Impatient Mobile`)** *OR* **Archetype 5 (`Everyday Breaker`)** | Mobile `390×844` *(or Desktop for Breaker)* | `55 / 75` *(or `80 / 75`)* | Mobile/split-screen clipping, low-patience task abandonment, double-click duplicates, Back/Refresh data loss, messy input bugs. |

*(For a fast 2-person panel, pair **Skimmer** + **Skeptic** or **Skimmer** + **Impatient Mobile / Breaker**.)*

---

## Execution Protocol (Strict True Isolation!)

1. **Define the Shared Mission Brief:**
   - Write 1 short shared mission card (e.g., `signup` cold start OR 3–4 identical JTBD missions on the target app) so all panelists' wrong turns, post-task `SEQ`, computed 10-item `SUS`, and abandonment thresholds are directly comparable.
   - Include any user-supplied **Real-User Grounding** (support tickets, reviews, churn quotes).
2. **Create a Panel Parent Directory:**
   - `<ARTIFACT_DIR>/customer-panel-<YYYYMMDD-HHMM>/`
   - Subfolders: `panelist-1-skimmer/`, `panelist-2-skeptic/`, `panelist-3-mobile-breaker/`.
3. **Spawn Fresh-Context Subagents (ZERO Cross-Contamination!):**
   - **NEVER** simulate Panelist 2 or 3 inside the same conversation context that ran Panelist 1! LLMs cannot un-see earlier findings, hidden buttons, or bug locations.
   - Invoke **one isolated `self` subagent per panelist** via `invoke_subagent(TypeName="self", Role="Customer Panelist — <Archetype>", ...)` — **always omitting `Model` or passing `Model: "inherit"`** per strict model inheritance rules!
   - Give each panelist:
     - Their own clean output folder (`panelist-N/`)
     - Their persona parameters (`patience_budget`, `initial_trust`, `viewport`, `prior_tools`, `reading_depth`)
     - The shared JTBD mission brief (WITHOUT any App Profile route list or other panelists' notes!)
     - Instructions to run Phases 1–3 strictly blindfolded (`audit-only` per panelist — do NOT unblindfold inside individual panelists!), using a fresh browser tab/clean storage state, and return only their `session.json` and `CUSTOMER_SIMULATION_REPORT.md` paths.
   - *(Note: If the target app requires manual human login/CAPTCHA or shares a single local Chrome DevTools session, run the isolated `self` subagents sequentially one-by-one so they don't collide on browser tabs — each still gets a **100% fresh conversation context** and cleared cookies/storage!)*
4. **Merge Into a Unified URL-Aware Convergence Report:**
   ```bash
   node <SKILL_DIR>/scripts/session-ledger.mjs merge-panel \
     --sessions "<PANEL_DIR>/panelist-1-skimmer/session.json,<PANEL_DIR>/panelist-2-skeptic/session.json,<PANEL_DIR>/panelist-3-mobile-breaker/session.json" \
     --out "<PANEL_DIR>/PANEL_SIMULATION_REPORT.md"
   ```
   - `merge-panel` normalizes URL pathnames (e.g., `/billing/104` + `/billing/888` → `route:/billing`) and canonical area buckets so convergence merges cleanly even when isolated panelists name a screen differently!
   - Any surface where **2 or more isolated panelists** hit friction, workarounds, or mental-model mismatches becomes a **Tier-1 Priority** in Phase 4!
5. **Proceed to Phase 4 (`modules/plan-handoff.md` — Coordinator Only):**
   - ONLY after all panelists complete and `PANEL_SIMULATION_REPORT.md` is generated does the parent coordinator lift the blindfold, diff all panelists' `MODEL-NNN` assumptions against codebase reality, and write one unified approval-gated `implementation_plan.md`!
