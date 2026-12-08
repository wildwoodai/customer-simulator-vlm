# Module: Plan Handoff — Phase 4 (Unblindfold, Mental-Model Diff & `/plan` Remediation Roadmap)

**TIMING GUARD (CRITICAL):** NEVER run this module until Phases 1–3 (the blindfolded Actor/Observer simulation, `CUSTOMER_SIMULATION_REPORT.md`, and `session-ledger.mjs validate` including its Realism Audit) are **100% complete**. Lifting the blindfold early ruins human simulation validity.

---

## Purpose

Turn verified human simulation evidence (`CHURN`, `BUG`, `HACK` workarounds, `MODEL` mental-model mismatches, `UX`, `COPY`, `UI`, Wrong Turns, post-task `SEQ`, and organic `GAP` capabilities) into an **approval-gated, engineering-grade Implementation Plan** — matching Antigravity's `/plan` workflow — **without editing a single line of application code until the user reviews and approves the plan**.

---

## Step-by-Step Phase 4 Procedure

### Step 4.1 · Lift the Blindfold, Inspect Workspace Rules & Check App Profile
1. Confirm `CUSTOMER_SIMULATION_REPORT.md` (and `PANEL_SIMULATION_REPORT.md` if `panel` preset was run) is saved and passes `session-ledger.mjs validate`.
2. If an App Profile exists (e.g., `profiles/marketing-pop-suite.md`), compare the profile's real services against what the blindfolded Actor actually discovered — note any **undiscovered/invisible services** as high-priority wayfinding findings!
3. Check if the target project workspace is available locally. *(If testing an external third-party website with no local source code, skip codebase file mapping and write a prioritized product/UX backlog plan instead!)*
4. Read active workspace rules (e.g., `GEMINI.md`, design-system lint rules, security/auth rules, test commands) so **100% of proposed fixes obey the project's canonical standards**.

### Step 4.2 · Mental-Model Diff & Root-Cause Codebase Mapping
1. **Mental-Model Diff (`MODEL-NNN` — CRITICAL v3.0 Step!):**
   - For EVERY `MODEL-NNN` comprehension probe logged during the simulation, inspect the actual implementation (billing logic, send handler, auto-save hook, permissions guard, deletion behavior) and compare **`Customer Assumed` vs. `Actual Code Reality`**.
   - Even when the Actor *wasn't* visibly upset during the run, any **silent mismatch** (e.g., Actor thought clicking "Send" shows a preview first, but code fires an immediate email; Actor thought trial auto-cancels, but Stripe auto-renews) becomes a **Tier-1 Track 1/Track 2 priority**!
2. **Trace All Findings to Root Causes:**
   - For EVERY `CHURN-NNN`, `BUG-NNN`, `HACK-NNN` (workaround), `high`/`medium` `UX`/`COPY`/`UI`, and `high` `GAP` item:
     - Locate the exact source file(s), component(s), API route(s), and copy string(s) responsible (cite clickable `file://` links with line numbers!).
     - Group multiple customer symptoms that share one root cause (e.g., *"2 wrong turns, 1 workaround, and 1 mental-model mismatch all stem from the Invoice Send modal component"*).
3. **Codebase Check on `GAP-NNN` (Missing Capabilities):**
   - Check whether a partial or hidden capability **already exists** in the codebase! If yes, the real fix is **discoverability / UI wiring** rather than building from scratch.
   - Estimate rough scope (`Small < 2h` · `Medium 1–2d` · `Large 3d+`) against Perceived Value impact.

### Step 4.3 · Write the Approval-Gated Implementation Plan Artifact
Write a clean, structured Markdown artifact at `<ARTIFACT_DIR>/implementation_plan.md` using `write_file` with:
```json
ArtifactMetadata: {
  "UserFacing": true,
  "RequestFeedback": true,
  "Summary": "Prioritized remediation and product plan generated from Customer Simulator v3.0 findings (Mental-Model Mismatches, Churn Points, Bugs, Improvised Workarounds, Copy/UX Wins, Design Fixes, and Organic Feature Gaps), ready for review before implementation."
}
```

Organize `implementation_plan.md` into these **6 crisp sections**:

1. **Executive Baseline & Target Lift**
   - Current simulation baseline: **Computed 10-item SUS**, **Average Post-Task SEQ (1–7)**, Peak Frustration / Final Trust / Perceived Value, Churn Points, Workarounds (`HACK`), Mental-Model Mismatches (`MODEL`), and totals by category.
   - Expected lift after Tracks 1–3 vs. Track 4.

2. **Track 1 · Copy, Jargon & Mental-Model Alignment (Zero-Risk Quick Wins — Ship First)**
   - Every `COPY-NNN`, confirmed `MODEL-NNN` mismatch, and low-risk `UX-NNN` finding mapped to exact `file:line`, showing **Current Text / Behavior → Proposed Plain-English Text / Reassurance Cue**.

3. **Track 2 · Churn-Point Blockers, Bugs & Forced Workarounds**
   - Every `CHURN-NNN`, `BUG-NNN`, and `HACK-NNN` ordered by severity (`blocker → high → medium → low`).
   - For each: Actor's raw quote, root cause (`file:line`), concrete fix approach, and regression check.

4. **Track 3 · Responsive, Visual & Wayfinding Polish**
   - Every `UI-NNN` (including split-screen `768×900` / mobile `390×844` breakage) and high-wrong-turn wayfinding fix, explicitly respecting workspace design rules (e.g., `npm run audit:design` if present).

5. **Track 4 · Organic Missing Capabilities (`GAP` Roadmap & Product Decisions)**
   - Grouped by Expectation Tier (**Table Stakes** → **High-Value Wins** → **Nice-to-Have**).
   - Flag clearly whether code already partially exists, propose the minimal lovable implementation, cite target files + effort estimate, and list **Open Product Decisions** for the user to approve, defer, or cut.

6. **Track 5 · Quantitative Post-Fix Verification Loop (`compare-runs` Proof!)**
   - Automated checks (`typecheck`, unit/integration tests, design linter).
   - **Blinded Before/After Customer Re-Verification (`Agent A/B` Pattern):** Re-run a fresh isolated `customer-actor` (`single-feature` or `presets/ab-test.md`) on the fixed build and run `session-ledger.mjs compare-runs --baseline <pre-fix/session.json> --candidate <post-fix/session.json>` to prove objective quantitative lift:
     - Verdict reaches `candidate-wins`
     - Wrong turns drop to `0`, forced workarounds (`HACK`) drop to `0`
     - Post-task **SEQ** rises to `>= 6/7`
     - **Computed 10-item SUS** rises above `75+` and Task Frustration stays well below the persona's abandon threshold
   - **Optional Generate-Then-Freeze:** Offer to freeze any resolved `blocker`/`high` bug path into a permanent Playwright E2E regression test.

### Step 4.4 · Pause & Hand Control to the User
- **DO NOT edit application code yet!**
- Highlight only the **key open decisions** (never re-summarize the entire artifact), and provide clickable links to:
  1. `implementation_plan.md`
  2. `CUSTOMER_SIMULATION_REPORT.md` (and `PANEL_SIMULATION_REPORT.md` if applicable)
  3. `CUSTOMER_NOTES.md`
- Mention that the user can:
  - Click **Proceed** / specify which tracks to build (e.g., *"Approve Tracks 1 & 2, plus GAP-001"*),
  - Run `/plan` for deeper interactive design on a major Track 4 capability, or
  - **Interview the simulated customer in-character** grounded strictly in their session memory!
