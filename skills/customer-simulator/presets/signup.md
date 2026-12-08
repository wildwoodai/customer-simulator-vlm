# Preset: `signup` — Cold-Start Evaluation, Sign-Up & First Real Win (v3.0)

**Goal:** Simulate a brand-new, non-technical prospective customer discovering the product cold, judging **Value vs. Hassle** and pricing transparency, completing sign-up and onboarding, landing in the empty workspace, and completing their **first real-world mission** — using the strict **Actor / Silent Observer split**, Mental-Model Comprehension Probes, post-task `SEQ (1–7)`, and computed 10-item `SUS`.

**Recommended Modules:** All 7 (`persona-engine`, `ux-clarity-audit`, `bug-hunter`, `feature-gap-radar`, `session-recorder`, `browser-drivers`, `plan-handoff`).

---

## Stage-by-Stage Customer Journey

Follow **Screenshot-Only Actor Perception** + **Latent-State-First** think-aloud on every screen. Log live via `session-ledger.mjs`.

### Mission 1 · Cold Landing, Value Proof & Pricing Comprehension
Call `session-ledger.mjs start-mission --title "Evaluate product & pricing" --goal "Figure out what this does, what it costs, and whether it's worth trying" --urgency medium`.
1. Open the landing URL at `1440×900` (do NOT scroll yet). Capture `01-landing-above-fold.png`.
2. **Actor First Glance:** Emit `latent_state` + 5-second reaction purely from the screenshot (*"Do I understand who this is for? Does this look worth switching from what I already use?"*).
3. Explore Pricing / FAQ / Trust cues strictly via visible links:
   - Watch for pricing contradictions, hidden fees, unclear trial/cancel terms, and dense text the Skimmer skips.
   - **Mandatory Mental-Model Probe (`MODEL-001`):** Before clicking Sign Up, ask the Actor: *"In your own words, what do you think happens when your free trial ends, and what will you be billed?"* Log `--type mental_model --assumed "..."` (diffed in Phase 4!).
4. Record `log-turn` with post-task **`--seq 1–7`** for *"Understand what it costs and how to start."*

### Mission 2 · Account Creation & Onboarding Setup
Call `session-ledger.mjs start-mission --title "Sign up & set up account" --goal "Create an account and get through setup without getting stuck" --urgency medium`.
1. Click the primary visible CTA (`02-signup-entry.png`).
2. **Auth Gate Protocol:** Never bypass Google SSO, MFA, CAPTCHA, or live payment walls. Run a brief Mental-Model Probe if payment/card info is requested early, pause cleanly for the user to complete the gate in the browser pane, and resume in the **same tab**.
3. **Onboarding Wizard (`04-onboarding-stepN.png`):**
   - Fill out profile using realistic, domain-matched human data (never `test`/`asdf`).
   - Test whether optional integrations (bank/social/calendar) feel clearly skippable without fear of breaking setup.
   - Let the **Observer** diagnose 4-Question Cognitive Walkthrough failures and jargon (`slug`, `OAuth`, `webhook`, `domain`) behind the mirror without handing dev terms to the Actor.
4. Record `log-turn --seq <1-7>` for onboarding completion.

### Mission 3 · Cold-Room Dashboard & First Tiny Real-World Win
Call `session-ledger.mjs start-mission --title "Complete first real action" --goal "Create or configure one real item and confirm it looks ready" --urgency high`.
1. Screenshot immediately upon landing in the workspace (`05-first-dashboard.png`):
   - **Cold-Room Test:** Does the Actor immediately spot their #1 next step, or freeze facing an overwhelming sidebar?
   - Check whether onboarding choices actually carried into the workspace.
   - Observe if the Actor clicks any card/stat that *looks* clickable (false affordance).
2. Complete the #1 most obvious first action naturally:
   - Measure latency (`--latency-ms`). If a Save/Create button sits dead `>= 3s` with no spinner, let the Actor double-click or doubt themselves naturally.
   - **Mandatory Mental-Model Probe (`MODEL-002`):** Before clicking Save/Send/Publish, ask the Actor: *"What do you think happens the moment you click this — does it save a private draft or send something live?"*
   - If the Actor gets blocked, let them improvise a realistic `workaround` (`HACK`) or abandon (`CHURN`) if frustration crosses their budget!
   - If it creates a shareable preview/link, inspect it briefly (or at `390×844` as Archetype 3).
3. **Natural Return Check:** Refresh once at the end of Mission 3 to confirm session, onboarding choices, and first created item all survived cleanly.
4. Record `log-turn --seq <1-7>` and `log-service` for each stage (`Landing & Pricing`, `Sign-Up & Auth`, `Onboarding`, `First-Time Dashboard`, `First Real Action`).

---

## Phase 3 & Phase 4 Closure
1. Have the Actor answer all **10 canonical Brooke SUS statements (`--sus-items`)** and give their honest **Value vs. Hassle** switching verdict (`set-scores`).
2. Run `render-report` and `validate` (check `realismWarnings`!).
3. Transition to **Phase 4 (`modules/plan-handoff.md`)** to unblindfold, diff every `MODEL-NNN` assumption against code, and write the approval-gated `implementation_plan.md`!
