# Preset: `ab-test` — Blinded A/B Variant & Before/After Customer Comparison (v3.1)

**Goal:** Operationalize **`Agent A/B`** (Lu & Wang, CHI EA 2026) and Phase 4 Track 5 post-fix verification by running **two strictly blinded, fresh-context isolated `customer-actor` subagents** with the exact same `PERSONA_MEMORY.md` and identical JTBD missions against **Variant A** (baseline / production / old design) and **Variant B** (candidate / staging / redesigned build) — then computing exact quantitative deltas via `session-ledger.mjs compare-runs`.

**Recommended Modules:** All 7 (skip `plan-handoff` if comparing two live external candidates; run `plan-handoff` if Variant B still surfaces unresolved regressions).

---

## Strict Blinding Rules (Eliminates Expectation & Sycophancy Bias!)

1. **Two Fresh `customer-actor` Subagents:** NEVER reuse Variant A's `customer-actor` conversation for Variant B! Variant B's Actor must enter 100% cold with zero memory of Variant A's buttons, copy, or bugs.
2. **Identical Persona & Missions:** Copy the exact same `PERSONA_MEMORY.md` (same `--patience-budget`, `--trust`, `--grounding-file`, viewport, and JTBD missions) into both `variant-a/` and `variant-b/`.
3. **Blinded Labels:** NEVER tell either Actor *"you are testing the old version"* or *"you are testing the improved/fixed version."* Pass `--variant-label "Variant A"` and `--variant-label "Variant B"` only to `session-ledger.mjs init` (never into the Actor's prompt).
4. **Clean Browser State:** Clear cookies/storage (or use a fresh browser context) between Variant A and Variant B.

---

## Execution Protocol

1. **Create an A/B Parent Directory:**
   - `<ARTIFACT_DIR>/customer-ab-<YYYYMMDD-HHMM>/`
   - Subfolders: `variant-a/` and `variant-b/`.
2. **Run Variant A (Baseline):**
   - `init` with `--preset ab-test --variant-label "Variant A" --url "<URL_A>"` (+ `--grounding-file` if provided).
   - Run `build-persona-card` to create `variant-a/PERSONA_MEMORY.md`.
   - Spawn fresh `customer-actor` (`Model: "inherit"`), run the exact 2–5 shared JTBD missions (including identical **Mental-Model Comprehension Probes**, post-task `SEQ 1–7`, and 10-item `--sus-items`), render `CUSTOMER_SIMULATION_REPORT.md`, and run `validate` + `customer-naturalness-critic`.
3. **Run Variant B (Candidate / Post-Fix):**
   - `init` with `--preset ab-test --variant-label "Variant B" --url "<URL_B>"` using identical budgets and viewport.
   - Copy `variant-a/PERSONA_MEMORY.md` into `variant-b/PERSONA_MEMORY.md` (keeping framing 100% identical!).
   - Spawn a **brand-new** `customer-actor` (`Model: "inherit"`), run the exact same JTBD missions on a clean browser state, render `CUSTOMER_SIMULATION_REPORT.md`, and run `validate` + `customer-naturalness-critic`.
4. **Run Quantitative A/B Diff (`compare-runs`):**
   ```bash
   node <SKILL_DIR>/scripts/session-ledger.mjs compare-runs \
     --baseline "<AB_DIR>/variant-a/session.json" \
     --candidate "<AB_DIR>/variant-b/session.json" \
     --label-a "Variant A (Baseline)" \
     --label-b "Variant B (Candidate)" \
     --out "<AB_DIR>/AB_COMPARISON_REPORT.md"
   ```
5. **Review Objective Verdict & Surface Diff:**
   - Inspect `verdict` (`candidate-wins`, `baseline-wins`, `mixed-tradeoff`, or `inconclusive`), `Δ Computed SUS`, `Δ Avg SEQ`, `Δ Wrong Turns`, `Δ Workarounds`, `Δ Peak Frustration`, plus **Resolved Surfaces** vs. **New/Regressed Surfaces**!
   - *(Tip: To increase statistical confidence on high-stakes redesigns, run 2–3 contrasting archetypes on both Variant A and Variant B!)*
