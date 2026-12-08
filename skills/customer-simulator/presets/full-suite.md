# Preset: `full-suite` — Mission-Driven End-to-End Customer Utilization (v3.0)

**Goal:** Simulate a real, non-technical paying customer running realistic **Job-to-be-Done (JTBD) missions** across an authenticated web application — defeating the robotic "QA-tour every tab in alphabetical order" artifact while still achieving broad workflow coverage, capturing mental-model traps, improvised workarounds, Two-Sided End-Client mobile reality, and ending with Phase 4 `/plan` handoff.

**Recommended Modules:** All 7 (`persona-engine`, `ux-clarity-audit`, `bug-hunter`, `feature-gap-radar`, `session-recorder`, `browser-drivers`, `plan-handoff`).

---

## Phase A · Blindfolded Orientation & Mission Planning

1. Start from the authenticated workspace home (`1440×900` — or `1024×768` / `768×900` if testing multitasking split-screen). *(If not signed in, chain `signup` first or pause at the login gate for the user.)*
2. **Screenshot above-the-fold first (`01-workspace-home.png`)** before touching DOM.
3. **Keep App Profiles Hidden From the Actor!** Do NOT read `profiles/marketing-pop-suite.md` into the Actor's prompt. Instead, let the Actor scan ONLY the visible navigation chrome and group the app into **4–6 cohesive real-world JTBD Missions** that naturally traverse the visible workflows (e.g., *Mission 1: Set up branding & capture a new lead → Mission 2: Create project & schedule session → Mission 3: Prepare & preview client invoice/contract → Mission 4: Deliver client files/portal & check mobile client view → Mission 5: Follow-up tasks, marketing/automation & billing/settings check*).

---

## Phase B · Execute Realistic JTBD Missions (With Frustration Carryover!)

For **each JTBD mission**, run the strict **Actor / Silent Observer loop**:

1. **Start Mission (`start-mission`):**
   - Call `session-ledger.mjs start-mission --title "..." --goal "..." --urgency <low|medium|high> --context "..."`.
   - Automatically decays prior `taskFrustration` to **30% carryover** so later missions stay responsive instead of flatlining at `0/100`!
2. **Organic Wayfinding (Satisficing, Not Alphabetical Auditing):**
   - Let the Actor guess where to click purely from the screenshot. If they misinterpret a nav label or miss a buried tab, let them make the natural Wrong Turn (`log-turn`)!
3. **Genuine Usage With Realistic Domain Data:**
   - Complete the mission using realistic messy human data (apostrophes, formatted currency/phones, real sample image upload when relevant) — respecting Safety Mode (never trigger real charges or email real third parties).
   - **No Forced QA Torture Per Tab:** Do NOT make a normal persona robotically hit empty submits and browser Back on every screen (save systematic torture checks for Phase D's optional **Archetype 5 Breaker pass** or `presets/panel.md`!).
   - **Natural Persistence & Latency Checks:** Measure interaction latency (`--latency-ms`); double-click ONLY if a button genuinely stalls `>= 2.5–3s` with no spinner; reload naturally after key saves to verify persistence.
4. **Mental-Model Probes & Workarounds:**
   - Run **at least 2–3 Mental-Model Comprehension Probes (`--type mental_model`)** across the session on high-stakes screens (Send/Publish, Auto-Save, Permissions, Plan/Billing).
   - If the Actor hits a missing or buried control, let them **improvise a workaround (`--type workaround`)** or genuinely abandon (`--type churn_point`) if `abandonAlert` fires!
5. **Zero-Quota Feature Gaps & Post-Task SEQ:**
   - Log `--type missing_feature` **ONLY** when the Actor organically looked for a capability during the mission or hit a Prior-Tool Baggage clash — zero per-screen quota!
   - End each discrete task with `log-turn --seq <1-7>` (post-task Single Ease Question) and record `log-service` for every workflow touched.

---

## Phase C · Two-Sided End-Client Mobile Handoff (`390×844`)

Whenever the app produces shareable client/public links (inquiry form, booking page, invoice/contract, portal, gallery, video watch link):
1. Copy **1–2 real share URLs** produced during Phase B.
2. Open them in a **fresh unauthenticated context at `390×844` mobile viewport** switching to **Archetype 3 (Unfamiliar End-Recipient)**!
3. Judge what the *customer's customer* experiences: clean branding, zero surprise login walls, clear next steps, readable mobile typography, and trustworthy payment/confirmation cues.

---

## Phase D · Trust-Critical Settings & Optional Breaker Spot-Check

1. **Trust & Admin Mission:** Have the Actor inspect **Settings, Plan/Billing, Team Permissions, and Sign Out** — running a Mental-Model Probe on cancellation/billing clarity and team visibility safety.
2. **Observer-Only Post-Discovery Profile Check:** If an App Profile exists (e.g., [profiles/marketing-pop-suite.md](../profiles/marketing-pop-suite.md)), the **Observer** now checks which real services the blindfolded Actor *never noticed or found* — logging any invisible/buried major service as a `confusion` wayfinding finding!
3. **Optional Breaker Spot-Check:** If the user also wants edge-case resilience coverage without running a full `panel`, run a brief **Mode 2 (`Everyday Breaker`)** pass from [modules/bug-hunter.md](../modules/bug-hunter.md) strictly on the 2–3 highest-risk forms.

---

## Phase 3 & Phase 4 Closure
1. Have the Actor answer all **10 canonical Brooke SUS statements (`--sus-items`)** + **Value vs. Hassle** switching trade-off (`set-scores`).
2. Run `render-report` and `validate` (review `realismWarnings`!).
3. Transition to **Phase 4 (`modules/plan-handoff.md`)** to unblindfold, diff every `MODEL-NNN` assumption against code, map root causes, and produce the approval-gated `implementation_plan.md` artifact!
