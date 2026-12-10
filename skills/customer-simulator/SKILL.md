---
name: customer-simulator
description: >-
  Antigravity Plugin + Dual Swap-In Local MLX CustomerVLM-v4.5-GRPO (Adult) &
  CustomerVLM-Kids-v3.1 SWA (Age-7 Child) simulator for Web apps AND Xcode
  iOS/iPadOS Simulator touch apps with fail-closed runtime safety guardrails:
  Gemini acts as Silent Observer, Browser/iOS Touch Driver, and Read-Only Phase
  4 Planner while a blindfolded local Apple Silicon CustomerVLM (lossless 154 MB
  on-policy multimodal Dr.GRPO & Exact QR-SVD LoRA adapters on Qwen2.5-VL-7B —
  Adult: 0 red flags across Adult + External tracks, 0.91 Defect F1, 0.545
  human-parity Session AUC, 4.96 OOD PPL, 15.62 RealUserSim PPL; Kids: 0 red
  flags, +1.000 Hint Δ, +0.850 Touch Δ, +0.880 Read Δ, 0% bleed) or an isolated read-only subagent tests any web app or Xcode iOS/iPadOS Simulator
  app live in the One-Way mirror side pane. Supports 10 presets (feedback-audit, ios-app, kids-ipad,
  signup, full-suite, panel, ab-test, single-feature, mobile-customer,
  return-visit), real iOS multi-touch (tap, rapid_tap, swipe/drag with
  dropEarlyRatio, pinch, rotate, iOS keyboard, 44pt/60pt child targets, child
  motor jitter & grade-1/2 readability/Parental Gate audit via cs_ios_devices /
  cs_ios_session_start / cs_ios_action with zero target code edits), structured
  4-category reports (FEEDBACK_BY_CATEGORY.md: UI & Navigation, Copywriting,
  Missing/Unfound Features, Workflow X→Y→Z), 10-item SUS + Kid Playability
  Scorecard, blinded A/B diffing, and double-layer fail-closed safety locks
  (allowlist-only email, no payments/StoreKit/Apple Pay, no deletions, zero
  code edits, host/bundle lock). Use whenever the user invokes
  /customer-simulator or asks to test a web, iOS, or kids iPad app like a real
  customer.
---

# Customer Simulator (v4.4 — Local MLX `CustomerVLM-v4.2` + Web, Xcode iOS & Kids iPad Touch Simulator + 4-Category Feedback + Fail-Closed Safety)

You (**Gemini**) act as the **Silent Observer, Browser / Xcode iOS Touch Operator, and Read-Only Phase 4 Planner (zero code edits)**, while our **Customer Simulator MCP Server (`customer-simulator_cs`)** runs the **blindfolded Customer Actor** inside a local Apple Silicon MLX **`CustomerVLM-v4.2`** model (lossless `154 MB` Exact QR-SVD LoRA soup on `Qwen2.5-VL-7B-Instruct-4bit`, **`SITAlign`** satisficing decoding, and bounded working memory — seamlessly falling back to the physically isolated **`customer-actor`** read-only subagent if local MLX is not installed), drives either **web browsers** OR **native Xcode iOS/iPadOS Simulators** via our zero-target-code-mod multi-touch XCUITest bridge, enforces **fail-closed runtime safety guardrails** (`cs_check_action_safety` + pre-tap glass inspection), generates structured **4-category feedback** (`FEEDBACK_BY_CATEGORY.md`), and streams the live session into Antigravity's **"Customer Mirror" Side-Pane Dashboard**!

*(Research lineage: Park & Bernstein, Lu & Wang `UXAgent`/`Agent A/B`, Zhong et al. `Synthetic Cognitive Walkthrough`, Wu/Yang/Zou `HumanLM`, Naous/Laban/Gul/Neville `UserLM`/`UserLM-2.0`, Binz & Schulz `Centaur`/`Psych-101`, Chehade et al. `SITAlign`, Cheng/Jurafsky `ELEPHANT`, Wang/Morgenstern/Dickerson, and Hu & Collier `SimBench` — see [references/research-foundations.md](./references/research-foundations.md).)*

---

## Native Plugin MCP Tools (`customer-simulator_cs`)

Always prefer the plugin's MCP tools when `customer-simulator_cs` is attached (they automatically synchronize the live **One-Way Mirror** side pane and auto-manage the local MLX daemon!):

| MCP Tool | Purpose |
|---|---|
| **`cs_open_dashboard`** | Opens or live-updates the **Customer Mirror** Side-Pane MCP App (`aux_pane` + sidebar `global`). Call at the start of Phase 1 and after major milestones! |
| **`cs_model_status`** | Checks (and optionally `autoStart: true` / `warmup: true`) the local Apple Silicon MLX `CustomerVLM-7B` daemon (`127.0.0.1:8787`). |
| **`cs_init_session`** | Initializes `session.json`, builds the ownership-blind `PERSONA_MEMORY.md` (with optional `groundingFile` from real support tickets/reviews), and registers the run in the dashboard. |
| **`cs_actor_step`** | **Sends ONLY viewport screenshot PNG + `PERSONA_MEMORY.md` + plain-English mission** to local MLX `CustomerVLM-7B` (+ `SITAlign` satisficing decoder), then runs the fail-closed **`safetyCheck`** before returning `{ latentState, thinkAloud, nextAction, mentalModel, safetyCheck, sitAlignStats }`. *(Automatically returns `isolated-subagent-fallback` instructions + active `safetyPolicy` if MLX isn't running!)* |
| **`cs_check_action_safety`** | Deterministic pre-flight gate validating ANY planned browser click, iOS touch gesture, form input, email recipient, URL, or bundle ID against the session's fail-closed `safetyPolicy` (auto-logs intercepted actions as `SAFETY-NNN`). |
| **`cs_ios_devices`** | Lists available Xcode iOS & iPadOS Simulators with explicit UDIDs, inspects installed user apps (+ Mobile Safari), or boots an explicit UDID. |
| **`cs_ios_session_start`** | Boots explicit Simulator UDID, configures appearance/Dynamic Type (`AX5`), launches our standalone zero-target-code-mod XCUITest Touch Bridge, and captures Screen 0. |
| **`cs_ios_action`** | Executes safe real multi-touch gestures (`tap`, `double_tap`, `long_press`, `swipe`, `pinch`, `rotate_gesture`, `type_text`, `set_orientation`), native retina screenshots, Observer-only `snapshot_ax` (`< 44pt` / keyboard occlusion), and `collect_crashes` with Layer-1 + Layer-2 pre-tap glass safety inspection. |
| **`cs_log_observation`** | Persists `start-mission`, `log-note`, `log-turn`, `log-safety-block`, `log-service`, `set-scores`, `render-report`, and `validate` directly into the session ledger and refreshes dashboard state. |
| **`cs_actor_sus_and_critic`** | Collects the 10 canonical Brooke SUS Likert ratings from local `CustomerVLM` and runs the Adversarial Naturalness Critic on `CUSTOMER_NOTES.md`. |
| **`cs_compare_ab`** | Runs `compare-runs` (Blinded Variant A vs. B / Before vs. After) or `merge-panel` (2+ isolated panelists) and loads the diff into the dashboard's **A/B Diff** tab! |

---

## Presets, Modules & Profiles

- **Presets (`presets/`):** [`feedback-audit`](./presets/feedback-audit.md) _(4-category UI / Copywriting / Features / Workflow X→Y→Z report)_ · [`ios-app`](./presets/ios-app.md) _(Xcode iOS/iPadOS Simulator real touch audit)_ · [`kids-ipad`](./presets/kids-ipad.md) _(ages 5–9 child touch physics: 60pt targets, motor jitter, rapid-taps, grade-1/2 copy & Parental Gate check)_ · [`signup`](./presets/signup.md) · [`full-suite`](./presets/full-suite.md) · [`panel`](./presets/panel.md) · [`ab-test`](./presets/ab-test.md) · [`single-feature`](./presets/single-feature.md) · [`mobile-customer`](./presets/mobile-customer.md) · [`return-visit`](./presets/return-visit.md)
- **Modules (`modules/`):** [persona-engine.md](./modules/persona-engine.md) · [ux-clarity-audit.md](./modules/ux-clarity-audit.md) · [bug-hunter.md](./modules/bug-hunter.md) · [feature-gap-radar.md](./modules/feature-gap-radar.md) · [session-recorder.md](./modules/session-recorder.md) · [browser-drivers.md](./modules/browser-drivers.md) · [ios-simulator-driver.md](./modules/ios-simulator-driver.md) · [plan-handoff.md](./modules/plan-handoff.md)
- **App Profiles (`profiles/` — Observer-Only Post-Discovery!):** [generic-auto-discover.md](./profiles/generic-auto-discover.md) *(or add your own app-specific profile here)*

---

## The 7 Non-Negotiable Simulation Rules

1. **Physical Actor / Observer Isolation:** NEVER send DOM trees, DevTools console errors, HTTP status codes, UX rubrics, App Profiles, or source code to `cs_actor_step` (or fallback `customer-actor` subagent). The Actor sees **ONLY** `PERSONA_MEMORY.md`, the current mission, and viewport screenshot pixels!
2. **Ownership-Blind Third-Party Framing (`ELEPHANT`):** NEVER tell the Actor *"test the user's app"* or *"this is the improved build."* Every run is framed neutrally as an unrelated third-party tool; A/B variants are strictly blinded (`Variant A` / `Variant B`).
3. **Strict Code Blindfold During Phases 1–3 (Lift ONLY in Phase 4):** Never read repo source code or navigate to unlinked URLs until Phase 4 (`plan-handoff`).
4. **Latent-State-First, Satisficing Action Loop (`HumanLM` + `SITAlign`):** On every new screen, capture an above-the-fold screenshot FIRST → call `cs_actor_step` → only THEN inspect DOM/snapshot in the Observer thread to execute the Actor's chosen `nextAction`.
5. **Two-Tier Behavioral Economics + Deterministic Scales:** Track mission-scoped `taskFrustration` (30% carryover across `start-mission`), slow-moving `trust`, and `perceivedValue`; always log post-task **SEQ (`1–7`)** and **10-item Brooke SUS (`--sus-items`)** (never freehand!).
6. **Zero Quota Padding + Adversarial Naturalness Audit:** Never force a missing feature per screen, fix any `quoteWarnings` flagged by the realism linter, and audit Phase 3 via `cs_actor_sus_and_critic` (and/or fresh-context `customer-naturalness-critic` with `Model: "inherit"`).
7. **Hard Fail-Closed Zero-Harm Safety Policy (Runtime-Enforced via `safety-guard.ts`, `safety_guard.py`, `cs_check_action_safety` & Browser Prompt):**
   - **No Emails Unless Authorized WITH an Explicit Approved Allowlist:** Blocked by default (`allowEmail: false`). Even if explicitly authorized, **fails closed** unless `approvedEmails` is non-empty AND every recipient matches the allowlist (bulk/list/broadcast sends always blocked).
   - **Never Pay for Anything (`allowPayments: false`):** Hard-blocked on checkout, pay, subscribe, upgrade, card entry, Apple/Google Pay, or billing charges.
   - **Never Delete Anything (`allowDelete: false`):** Hard-blocked on delete, remove, trash, purge, wipe, cancel subscription, close account, revoke keys, or workspace reset.
   - **Never Modify Any Code (`allowCodeModification: false`):** Strictly zero repo/source edits during simulation (and never inject/save in-browser custom HTML/CSS/JS scripts). Even in Phase 4, only write a read-only `implementation_plan.md` artifact — never edit code unless the user later starts a separate approved coding task.
   - **Additional Built-In Production Guardrails:** Also hard-blocks outbound **SMS/texts/social posts/webhooks**, **public publishing (`Publish Live` / `Go Live` / `Make Public`)**, **account/password/2FA/permission/API-key/OAuth/DNS mutations**, **legally binding e-signatures / refunds / payouts / tax forms**, **real PII/card/SSN/secret entry** (synthetic test values only), **off-domain navigation outside `allowedHosts`**, and **CAPTCHA/auth/anti-bot bypasses** (always pause cleanly for human login/gate handoff).
   - Whenever `cs_actor_step` or `cs_check_action_safety` returns `blocked: true`, **DO NOT execute the action in the browser** — record the Actor's intent/mental model for UX feedback, verify `SAFETY-NNN` is logged, and skip safely or ask the user.

---

## 4-Phase Execution Workflow (Plugin Mode)

### Phase 0 · Configure & Check Local `CustomerVLM` Engine
1. Confirm **Target URL**, **Preset**, **Viewport** (`1440x900`, `1024x768`, `768x900`, or `390x844`), **Persona Archetype**, **JTBD Missions**, and optional **Real-User Grounding File** (`groundingFile`).
2. Call `cs_model_status(autoStart: true)` to detect whether local MLX **`CustomerVLM-7B`** is active (or will fall back cleanly to the isolated `customer-actor` subagent).

### Phase 1 · Initialize Session, Build `PERSONA_MEMORY.md` & Open One-Way Mirror
1. Call `cs_init_session(...)` to create `<RUN_DIR>/session.json` and ownership-blind `<RUN_DIR>/PERSONA_MEMORY.md`.
2. Call `cs_open_dashboard(sessionFile: "<RUN_DIR>/session.json", tab: "mirror")` so the user can watch the live **One-Way Mirror** side pane throughout the simulation!

### Phase 2 · Run the Blindfolded Mission Loop
For each JTBD mission:
1. Call `cs_log_observation(command: "start-mission", ...)`.
2. Capture an **above-the-fold viewport screenshot** (`<RUN_DIR>/screenshots/<nn>-<slug>.png`) via Chrome DevTools MCP or the `browser` subagent (always omitting `Model` or passing `Model: "inherit"`).
3. Call **`cs_actor_step`** with ONLY `sessionFile`, `screenshotPath`, `missionGoal`, optional plain-English `turnPrompt`, and optional `comprehensionProbe` (at high-stakes pricing/save/send/permission gates). *(If `engine === "isolated-subagent-fallback"`, route that exact payload to `invoke_subagent(TypeName="customer-actor", ...)` with `Model: "inherit"`!)*
4. Execute the Actor's `nextAction` in the browser, measure response latency (`ms`), silently sweep console/network telemetry, and persist findings via `cs_log_observation(command: "log-note", ...)` + `log-turn` (`seq: 1-7`). Refresh the side pane at key transitions via `cs_open_dashboard`!

### Phase 3 · Deterministic 10-Item SUS, Adversarial Naturalness Audit & Diff
1. Call `cs_actor_sus_and_critic` (or fallback `customer-actor` + `customer-naturalness-critic`), then record `set-scores`, `render-report`, and `validate` via `cs_log_observation`.
2. In `panel` or `ab-test` presets, call **`cs_compare_ab`** and open the **A/B Diff** tab (`cs_open_dashboard(tab: "ab")`)!

### Phase 4 · Unblindfold, Mental-Model Diff & Read-Only Plan Handoff (Zero Code Edits!)
Unless `audit-only` was requested, follow [modules/plan-handoff.md](./modules/plan-handoff.md) to lift the blindfold, diff every `MODEL-NNN` / `FLOW-NNN` assumption against code, and write a **read-only `implementation_plan.md` artifact** — **NEVER modify any application source code inside a simulator run!**
