# Module: Session Recorder v3.1 (Persona Grounding, Missions, SEQ, Computed SUS, A/B Diff & Realism Audit)

Never rely on working memory across a multi-screen browser session. The **Silent Observer** persists every persona card, mission, Actor raw think-aloud, latent state, workaround, mental-model probe, latency measurement, and screenshot live via [scripts/session-ledger.mjs](../scripts/session-ledger.mjs).

---

## 1. Run Directory Structure

Default location: `<ARTIFACT_DIR>/customer-sim-<YYYYMMDD-HHMM>/`

```text
customer-sim-20261207-1530/
├── session.json                    # Schema v3 (v3.1) structured ledger
├── PERSONA_MEMORY.md               # Ownership-blind Actor memory card (only file read by Actor on turn 1)
├── GROUNDING_EXCERPTS.md           # Optional real support tickets / reviews ingested via --grounding-file
├── CUSTOMER_NOTES.md               # Live chronological Actor think-aloud & Observer log
├── CUSTOMER_SIMULATION_REPORT.md   # Prioritized report + Mental Models + Workarounds + Phase 4 manifest
└── screenshots/                    # Verified viewport screenshots sent to customer-actor
```

---

## 2. Live CLI Commands (v3.1)

### A. Initialize Session (With Persona Budgets & Optional `--grounding-file`)
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs init \
  --out "<RUN_DIR>" \
  --preset "<signup|full-suite|panel|ab-test|single-feature|mobile-customer|return-visit>" \
  --url "<starting-url>" \
  [--variant-label "<Variant A|Variant B>"] \
  --viewport "<1440x900|1024x768|768x900|390x844>" \
  --persona "<persona name & archetype>" \
  --driver "<chrome-devtools|browser-subagent>" \
  --actor-isolation "isolated-subagent" \
  --patience-budget <55-85> --trust <65-85> --value 50 \
  [--grounding "<1-line summary>"] \
  [--grounding-file "<path/to/real-support-tickets-or-reviews.txt>"]
```

### B. Build Ownership-Blind Persona Memory Card (`build-persona-card`)
Generates `<RUN_DIR>/PERSONA_MEMORY.md` (strictly ownership-blind; includes any ingested `--grounding-file` excerpts) to hand directly to `customer-actor` on turn 1:
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs build-persona-card \
  --session "<RUN_DIR>/session.json" \
  --name "<Persona Name>" \
  --role "<Day job>" \
  --domain-literacy "<novice|practitioner|expert>" \
  --tech-fluency "<low|everyday-consumer|moderate>" \
  --reading-depth "<ultra-low|low|selective>" \
  --risk-aversion "<what makes them nervous>" \
  --urgency "<situational urgency>" \
  --switching-trigger "<why they opened this unfamiliar site today>" \
  --prior-tools "<Gmail, Google Calendar, spreadsheets, ...>" \
  --daily-frustrations "<concrete daily annoyances>" \
  --money-anxieties "<billing/trust guardrails>" \
  [--sample-phrases "<how they naturally talk>"] \
  [--grounding-file "<optional path>"]
```

### C. Start Each JTBD Mission (`start-mission`)
Decays prior `taskFrustration` to **30% carryover** so long sessions stay responsive without flatlining:
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs start-mission \
  --session "<RUN_DIR>/session.json" \
  --title "<Short mission title>" \
  --goal "<Concrete real-world job to be done>" \
  --urgency "<low|medium|high>" \
  [--context "<Situational trigger>"]
```

### D. Log Every Observation, Workaround, Mental-Model Probe & 4-Category Feedback Event Live (`log-note`)
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs log-note \
  --session "<RUN_DIR>/session.json" \
  --type "<churn_point|bug|confusion|wording|design|missing_feature|workaround|mental_model|workflow_mismatch|thought|delight>" \
  [--feedback-category "<ui_navigation|copywriting|features|workflow>"] \
  --severity "<blocker|high|medium|low|info>" \
  --area "<Screen or Workflow>" [--location "<Exact page/section/button>"] \
  --url "<exact-url>" \
  --latent-state "<Actor's LATENT_STATE>" \
  --quote "<Actor's raw THINK_ALOUD — ZERO UX/dev jargon, hedges, or ownership leaks!>" \
  --summary "<Crisp 1-line Observer diagnosis>" \
  [--clicked "<X — button/link clicked>"] [--expected-outcome "<Y — pre-click expectation>"] [--got-outcome "<Z — actual outcome>"] \
  [--copy-excerpt "<verbatim confusing text/directions>"] [--understood "<yes|partial|no>"] \
  [--missing-feature "<Required for missing_feature>"] [--feature-status "<missing|unfound>"] [--where-looked "<where customer searched>"] \
  [--assumed "<Required for mental_model>"] [--reality "<Verified reality or Pending Phase 4>"] \
  [--repro "<Steps>"] [--expected "<Observer note>"] [--actual "<Outcome + [Telemetry: ...]>"] \
  [--latency-ms <measured-ms>] [--screenshot "<Path to verified screenshot>"]
```

- `render-report` automatically emits **Section 2B (Structured Feedback by Category A–D)** inside `CUSTOMER_SIMULATION_REPORT.md` **AND** writes a standalone **`FEEDBACK_BY_CATEGORY.md`** right next to it!

- **Live Expanded Realism Linter:** Returns `quoteWarnings` immediately if `--quote` contains dev/UX jargon, AI clichés (`"I wonder why it doesn't..."`, `"Oh wow"`), **RLHF Assistant-Bias diplomatic hedges** (`"While the layout is generally intuitive..."`, `"it would be helpful if..."`, `"user-friendly"`), **ownership leaks** (`"your app"`, `"you built"`), or essay-length multi-clause prose!

### E. Log Wayfinding Turns & Post-Task SEQ (`log-turn`)
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs log-turn \
  --session "<RUN_DIR>/session.json" \
  --task "<Short task name>" --goal "<Goal>" --url "<url>" \
  --first-guess "<First visual guess>" --actual-location "<Actual location>" \
  --wrong-turns <0..N> --steps <1..N> --seq <1..7> \
  --outcome "<completed|workaround|abandoned|blocked>"
```

### F. Log Service / Stage Coverage (`log-service`)
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs log-service \
  --session "<RUN_DIR>/session.json" \
  --service "<Visible Service or Stage>" --url "<url>" \
  --status "<passed|friction|broken|blocked|skipped>" --summary "<1-sentence verdict>"
```

### G. Record Deterministic 10-Item Brooke SUS (`set-scores`)
Send all **10 canonical Brooke (1996) SUS statements (`1 = Strongly Disagree` to `5 = Strongly Agree`)** to `customer-actor`:
1. *"I think that I would like to use this system frequently."*
2. *"I found the system unnecessarily complex."*
3. *"I thought the system was easy to use."*
4. *"I think that I would need the support of a technical person to be able to use this system."*
5. *"I found the various functions in this system were well integrated."*
6. *"I thought there was too much inconsistency in this system."*
7. *"I would imagine that most people would learn to use this system very quickly."*
8. *"I found the system very cumbersome to use."*
9. *"I felt very confident using the system."*
10. *"I needed to learn a lot of things before I could get going with this system."*

```bash
node <SKILL_DIR>/scripts/session-ledger.mjs set-scores \
  --session "<RUN_DIR>/session.json" \
  --clarity <1-10> --design <1-10> --reliability <1-10> --completeness <1-10> \
  --sus-items "<r1,r2,r3,r4,r5,r6,r7,r8,r9,r10>" \
  --would-buy "<yes|maybe|not-yet>" \
  --value-vs-hassle "<Actor's blunt trade-off vs. current tools>" \
  --verdict "<Actor's blunt bottom line>"
```

### H. Render, Realism Audit, Panel Merge & Blinded A/B Diff
```bash
node <SKILL_DIR>/scripts/session-ledger.mjs render-report \
  --session "<RUN_DIR>/session.json" \
  --out "<RUN_DIR>/CUSTOMER_SIMULATION_REPORT.md"

node <SKILL_DIR>/scripts/session-ledger.mjs validate --session "<RUN_DIR>/session.json"

# Multi-persona panel convergence (presets/panel.md):
node <SKILL_DIR>/scripts/session-ledger.mjs merge-panel \
  --sessions "<RUN_1>/session.json,<RUN_2>/session.json,<RUN_3>/session.json" \
  --out "<PANEL_DIR>/PANEL_SIMULATION_REPORT.md"

# Blinded A/B or Before/After comparison (presets/ab-test.md & Phase 4 Track 5):
node <SKILL_DIR>/scripts/session-ledger.mjs compare-runs \
  --baseline "<RUN_A>/session.json" \
  --candidate "<RUN_B>/session.json" \
  --label-a "Variant A (Baseline)" --label-b "Variant B (Candidate)" \
  --out "<AB_DIR>/AB_COMPARISON_REPORT.md"
```

### I. Phase 3 Adversarial Naturalness Critic (`customer-naturalness-critic`)
After `validate`, spawn a fresh-context **`customer-naturalness-critic`** (`Model: "inherit"`) pointed at `<RUN_DIR>/CUSTOMER_NOTES.md` to catch any subtle Assistant-Bias tone or sycophancy that regex rules miss!
