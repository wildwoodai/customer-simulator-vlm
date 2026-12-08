# Preset: `single-feature` — Focused Single-Workflow Mission Audit & Post-Fix Re-Verification (v3.0)

**Goal:** Run a fast, authentic, non-technical customer mission on **one specific workflow, screen, or newly shipped fix** (e.g., *Invoicing*, *Form Builder*, *Social Scheduler*, *Client Portal*, or *Checkout*) — ideal for validating a new feature or running the **Phase 4 Track 5 quantitative re-verification loop**.

**Recommended Modules:** All 7 (`persona-engine`, `ux-clarity-audit`, `bug-hunter`, `feature-gap-radar`, `session-recorder`, `browser-drivers`, `plan-handoff` — skip `plan-handoff` when running in `audit-only` or post-fix re-verification mode).

---

## Focused Mission Protocol (6 Steps)

1. **Start Mission (`start-mission`):**
   - Frame a concrete, realistic real-world goal for this single feature (not *"test the invoice page"*, but *"Send a $4,250 split-payment invoice to Hannah & Liam O'Connor and preview what they'll see"*).
2. **Wayfinding From Workspace Home:**
   - Start from the app's home/dashboard (not a deep URL unless testing an external share link) and let the **Actor** find the target feature purely from screenshots. Log wrong turns naturally via `log-turn`!
3. **First-5-Second Visual Reaction (`latent_state` First):**
   - Screenshot above-the-fold first (`read_file`), capture the Actor's 1-line `latent_state` + raw reaction, and let the **Observer** check clarity, hierarchy, and jargon behind the mirror.
4. **Execute Real-World Mission + Mental-Model Probe:**
   - Complete the core goal using messy realistic domain data (apostrophes, formatted phones/currency, multi-line notes, real sample upload if offered).
   - Measure latency (`--latency-ms`) and run **1 Mental-Model Comprehension Probe (`--type mental_model`)** right before the main Save/Send/Publish action!
   - If blocked or missing a control, record any improvised **workaround (`--type workaround`)** rather than magically knowing a hidden shortcut.
   - Verify persistence with a natural refresh/return check, and inspect any generated preview, share link, email preview, or export as the end recipient (`390×844` if client-facing!).
5. **Organic Gap Check & Post-Task SEQ:**
   - Log `--type missing_feature` **ONLY** if the Actor genuinely bumped into a missing expectation during the mission (zero forced quota!).
   - Record `log-turn --seq <1-7>` and `log-service`.
6. **Score, Validate & Compare (If Re-Verifying Fixes):**
   - Answer all **10 canonical Brooke SUS statements (`--sus-items`)** + **Value vs. Hassle** verdict (`set-scores`), run `render-report`, and run `validate`.
   - If running as a **post-fix re-verification**, compare before vs. after: Wrong Turns (`→ 0`), Workarounds (`→ 0`), Post-Task `SEQ` (`>= 6/7`), Peak Frustration, and Computed `SUS` (`>= 75`).
   - Otherwise, transition to **Phase 4 (`modules/plan-handoff.md`)** unless `audit-only` was requested!
