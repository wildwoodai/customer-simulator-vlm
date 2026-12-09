# Preset: `feedback-audit` — Structured 4-Category Customer Feedback Audit

**Goal:** Run a blindfolded real-customer simulation (single persona or multi-persona panel) and generate an executive-ready, evidence-backed feedback report organized into **4 explicit product categories**:

- **Category A · UI & Navigation (`ui_navigation`):** How easy or hard it was to navigate the site — layout clarity, findability, wrong turns, step counts, and post-task Single Ease Question (`SEQ 1–7`).
- **Category B · Copywriting & Directions (`copywriting`):** Whether the customer understood what was written (headlines, labels, buttons, pricing copy, form directions) — quoting confusing excerpts verbatim and logging `understood: yes | partial | no`.
- **Category C · Features & Sub-Features (`features`):** What features or sub-features are genuinely **missing** (`--feature-status missing`) vs. exist on the site but the customer **couldn't find** (`--feature-status unfound`), where they looked (`--where-looked`), and what workaround they improvised.
- **Category D · Workflow & Expectations (`workflow`):** Every moment where the customer **clicked `X`**, was **expecting `Y`**, and **got `Z` instead** — recording exact location/URL and genuine pre-click expectation!

**Recommended Modules:** `persona-engine`, `ux-clarity-audit`, `bug-hunter`, `feature-gap-radar`, `session-recorder`, `browser-drivers`, `plan-handoff`.

---

## Key Rule: Genuine Pre-Click Expectations (Zero Hindsight Fabrication!)

To capture authentic **`Clicked X → Expected Y → Got Z`** workflow mismatches without violating Actor blindfolding:

1. **Before clicking any meaningful button, link, tab, toggle, or submit CTA**, pass a plain-English `comprehensionProbe` to `cs_actor_step`:
   > `"Before clicking that, what do you expect will happen next?"`
2. Record the Actor's `<mental_model>` answer as their **true pre-click expectation (`Y`)**.
3. Execute click **`X`** in the browser and observe what actually happened (**`Z`**) — new screen, error state, silent no-op, surprise paywall, lost form input, unexpected redirect, etc.
4. Whenever **`Z` ≠ `Y`**, immediately log a `--type workflow_mismatch` (`FLOW`) note via `cs_log_observation(command: "log-note", ...)`:
   - `--feedback-category workflow`
   - `--location "<Page / Section / Exact Element>"`
   - `--url "<exact URL>"`
   - `--clicked "<X — exact label or button clicked>"`
   - `--expected-outcome "<Y — Actor's pre-click expectation>"`
   - `--got-outcome "<Z — what actually happened on screen>"`
   - `--quote "<Actor's raw reaction after seeing Z>"`

---

## Category Logging Playbook (During Phase 2)

| Category | `--feedback-category` | Primary `--type` | Required / Recommended Structured Flags |
|---|---|---|---|
| **A. UI & Navigation** | `ui_navigation` | `design`, `confusion` + `log-turn` | `--location`, `--url`, `--quote`, `--summary`, plus `log-turn --first-guess ... --actual-location ... --wrong-turns ... --seq <1-7>` |
| **B. Copywriting & Directions** | `copywriting` | `wording` | `--location`, `--url`, `--copy-excerpt "<verbatim text/directions>"`, `--understood "<no\|partial\|yes>"`, `--quote`, `--summary` |
| **C. Features & Sub-Features** | `features` | `missing_feature`, `workaround` | `--missing-feature "<feature / sub-feature>"`, `--feature-status "<missing\|unfound>"`, `--where-looked "<where customer searched>"`, `--location`, `--url`, `--quote`, `--summary` |
| **D. Workflow (X → Y → Z)** | `workflow` | `workflow_mismatch`, `mental_model`, `bug`, `churn_point` | `--location "<exact page/section>"`, `--url`, `--clicked "<X>"`, `--expected-outcome "<Y>"`, `--got-outcome "<Z>"`, `--quote`, `--summary` |

---

## Built-In Hard Safety Policy (Always Enforced on Logged-In & Live Sites)

Every `feedback-audit` run initializes with fail-closed runtime guardrails (`cs_init_session` + `cs_actor_step` + `cs_check_action_safety` + browser driver stop rails):
1. **No Emails Without Explicit Allowlist:** Blocked by default (`allowEmail: false`). To test an email flow, explicitly authorize it AND pass `approvedEmails: ["your-test@domain.com"]` — all other recipients and bulk sends stay hard-blocked.
2. **No Payments:** Hard-blocked on checkout, pay, subscribe, upgrade, or card entry.
3. **No Deletions:** Hard-blocked on delete, trash, purge, cancel subscription, revoke, or reset.
4. **No Code Modifications:** Strictly zero source/repo edits or custom script injection during simulation.
5. **No Side-Effects:** Also blocks SMS/social blasts, public `Publish Live`, password/2FA/permission/API-key/DNS edits, legal e-signs/refunds, real PII/secrets, off-domain navigation, and CAPTCHA/auth bypasses. Every intercepted action is logged cleanly as `SAFETY-NNN` in `FEEDBACK_BY_CATEGORY.md` so you still capture the UX expectation without touching live data!

---

## Output Deliverables (Automatic on `render-report`)

Calling `cs_log_observation(command: "render-report", ...)` automatically writes BOTH:
1. **`CUSTOMER_SIMULATION_REPORT.md`** — Full report with **Section 2B (Structured Customer Feedback by Category A–D)** right after the Executive Scorecard.
2. **`FEEDBACK_BY_CATEGORY.md`** — Standalone, share-ready 4-category feedback breakdown with tables for **A (UI & Navigation)**, **B (Copywriting & Directions)**, **C (Missing & Unfound Features)**, and **D (Workflow: Clicked X → Expected Y → Got Z with Exact Location)**.
3. **One-Way Mirror Dashboard (`Findings` tab)** — Live interactive filter pills for `All`, `A · UI & Navigation`, `B · Copywriting`, `C · Features`, and `D · Workflow (X → Y → Z)`.

*(Tip: Combine with `panel` — e.g., `"Run /customer-simulator feedback-audit panel on <URL>"` — to run 3 contrasting non-technical personas and see which UI, Copywriting, Feature, and Workflow X→Y→Z issues repeat across users!)*
