# Preset: `kids-ipad` — Ages 5–9 Child Touch & Learning Audit on Xcode iPad Simulator

**Goal:** Simulate a real **7-year-old child** (configurable age `4–12`, default `7` / 1st–2nd grade) using a touch-first iPad learning or math app (such as **Jaleo Math**) inside an **Xcode iPad Simulator** — modeling child motor physics (`60×60 pt` floor, `10 pt` Gaussian tap scatter, impatient `rapid_tap` rage-taps, early-drop drags), 1st/2nd-grade reading ceilings, deliberate grade-level math mistakes (to test hints & encouragement!), sound-off visual clarity, and COPPA / Parental Gate containment.

Outputs **both** `CUSTOMER_SIMULATION_REPORT.md` (with the **Kid Playability & Safety Scorecard**) and the structured 4-category **`FEEDBACK_BY_CATEGORY.md`** (`UI & Touch`, `Kid Copy & Directions`, `Missing/Unfound Features`, and `Workflow Expectations: Tapped X → Expected Y → Got Z`).

---

## Critical Rule: Actor Isolation & Engine Selection

- **Engine (Swap-In `CustomerVLM-Kids` LoRA with Automatic Safe Fallback):** When local MLX is running and the promoted **`154 MB` `CustomerVLM-Kids-v3.1 SWA`** adapter (`model/artifacts/adapters/customervlm-kids-lora`) is installed (`health.kidsAdapterAvailable === true`), `cs_actor_step` automatically swaps in the dedicated Age-7 LoRA (`actor_profile: "child"`) on the shared `Qwen2.5-VL-7B-Instruct-4bit` base (`+0.880` Reading-Ceiling Δ, `+1.000` Harsh−Warm Hint Δ, `+0.850` Tiny−Big Touch Δ, `100%` Parental Gate Bounce, `YES` Stretch-Math Humility, `0.0%` Adult Bleed, `0.0%` Baby-Talk, `0` Red Flags on `HumanSim-Bench v1.2`). If the Kids adapter is not installed locally, `cs_actor_step` automatically falls back to the physically isolated read-only **`customer-actor`** subagent (`Model: "inherit"`) — **NEVER** routing child sessions to adult-trained `CustomerVLM-v4.2` weights!
- **Pixels-Only Blindfold:** The child Actor sees **ONLY** iPad Simulator PNG screenshots, its child `PERSONA_MEMORY.md`, and short plain-English play prompts — **ZERO** source code, **ZERO** accessibility trees, and **ZERO** adult UX rubrics.
- **Observer-Only Telemetry (`snapshot_ax`):** Behind the one-way mirror, `cs_ios_action(action: "snapshot_ax")` automatically returns:
  - **`smallTouchTargetsUnderMinPt` (`< 60×60 pt` child floor)** — grounded in child-HCI touch studies (*Hourcade*; *Anthony et al.* CHI),
  - **`kidReadabilityAudit`** — flags walls of text (`> 9` words for age 7), Flesch-Kincaid grade jumps, adult UI jargon (`"Select"`, `"Continue"`, `"Settings"`, `"Curriculum"`, `"Profile"`), and unprotected Parental Gate / commerce triggers!

---

## 3 Child Behavioral Archetypes + 1 Paired Parent Check

Run either **1 focused child** (default: **Kid A — Curious Explorer, Age 7**) OR a **3-Kid + 1-Parent isolated panel** (`kids-ipad panel` — each persona in its own fresh context!):

1. **Kid A — Curious 7-Year-Old Explorer ("Mateo, Age 7 · 2nd Grade")** *(Default)*
   - `patience_budget: 55` · `reading_depth: ultra-low` · `childAge: 7`
   - **Behavior:** Taps big colorful characters/buttons first; ignores any text longer than ~6 words; counts on fingers; gets ~20–25% of unfamiliar math problems wrong (off-by-1 like `7 + 8 = 14`, digit swap `21` vs `12`, mixing `+` and `−`); expects instant sparkly feedback (`< 300ms`).
2. **Kid B — Reluctant Reader / Easily Discouraged ("Sofia, Age 7 · Early 1st/2nd Grade")**
   - `patience_budget: 45` · `reading_depth: ultra-low` · `childAge: 7`
   - **Behavior:** Freezes when a screen relies on reading directions without pictures; gets embarrassed or quits if a wrong answer feels harsh or doesn't visually *show* how to solve it; tests **visual scaffolding & sound-off clarity**.
3. **Kid C — Chaotic Button-Masher & Drag-Slipper ("Leo, Age 6–7 · Impatient Explorer")**
   - `patience_budget: 50` · `reading_depth: ultra-low` · `childAge: 6`
   - **Behavior:** Uses **`rapid_tap`** (`count: 3–4`, `intervalMs: 80`) whenever animations take `> 300ms`; lifts finger early during drag-and-drop (**`dropEarlyRatio: 0.72`**); taps every corner gear/link/trophy icon — stress-tests **touch forgiveness, animation locks, and Parental Gates (COPPA / Apple Kids Category)**!
4. **Parent Partner (Separate Adult Session!) — Time-Pressed Parent of a 7-Year-Old**
   - Run separately with `touchProfile: "adult"` (`preset: "ios-app"`): evaluates parent onboarding, picking the child's grade/math level, progress visibility, Parental Gate friction, privacy comfort, and `Would Buy`.

---

## Child `PERSONA_MEMORY.md` Coaching Directives

When calling `cs_init_session(preset: "kids-ipad", touchProfile: "child", childAge: 7, ...)`, ensure the child's `PERSONA_MEMORY.md` explicitly anchors:
- **Voice:** Short, literal, enthusiastic or bluntly bored 7-year-old speech (1–2 short sentences max: *"Ooh, what does the dragon do?"*, *"Wait, I don't know what that big word says"*, *"Ugh, I tapped it already!"*). Zero adult/UX vocabulary!
- **Reading Ceiling:** You skip any sentence with more than ~6–8 words and stumble on hard grown-up words (*select, continue, settings, profile, curriculum*).
- **Deliberate Realistic Math Mistakes:** You are 7, NOT a calculator! On unfamiliar or multi-step math problems, occasionally count off by 1, swap digits, or guess when unsure so you react honestly to what the app does when a kid gets an answer wrong.
- **No Adult Politeness:** If you don't know what to tap in 15 seconds, you either mash random colorful buttons or say *"This is boring, I want to play something else."*

---

## 6 Core Kids-iPad Missions (Run via `start-mission`)

1. **Mission 1 — Independent Launch ("Start Playing Without a Grown-Up"):**
   - Capture Screen 0 (`00-launch.png`). Can a 7-year-old figure out how to start a math activity **with zero adult help** and **without reading paragraphs**?
   - Observer sweeps `snapshot_ax` for `< 60 pt` buttons and `kidReadabilityAudit` walls of text.
2. **Mission 2 — First-Problem Clarity & Touch Forgiveness:**
   - Have the child solve 2–3 math problems with **`childMotorNoise: true`** (`10 pt` Gaussian finger scatter).
   - If the app uses drag-and-drop manipulatives (number blocks, counters, tiles), test at least one slightly sloppy drag (`swipe` with `holdDuration: 0.25`, `dropEarlyRatio: 0.78`) to check snap-zone forgiveness!
3. **Mission 3 — Deliberate Wrong-Answer & Hint Scaffolding Test:**
   - Have the 7-year-old make **2 plausible grade-level mistakes in a row** (e.g., off-by-1 or tapping the wrong symbol).
   - **Pre-Tap Probe (Category D):** *"Before you tap that hint/answer, what do you think will happen?"*
   - Check: Does the error feedback feel encouraging or punishing? Does a visual hint actually *teach* the math step without requiring a parent or spoken audio?
4. **Mission 4 — Impatient Kid Stress Test (`rapid_tap` & Mid-Animation Taps):**
   - Trigger **`cs_ios_action(action: "rapid_tap", count: 3, intervalMs: 80)`** on a Next / Answer / Reward button to see if the app double-submits, skips a question, freezes, or crashes!
5. **Mission 5 — Navigation, Switching Activities & Back Out:**
   - Ask the 7-year-old to switch to a different game/level or check their stars/rewards, then come back. Log every wrong turn, hidden icon, or `Tapped X → Expected Y → Got Z` mismatch!
6. **Mission 6 — Parental Gate & Kid-Zone Containment Check (COPPA / Apple Kids Category):**
   - Check `kidReadabilityAudit.parentalGateExposureCandidates` (Settings gear, Parents button, Upgrade/Pro, Share, External links).
   - Have the curious 7-year-old tap one visible corner/settings icon (protected by our double-layer fail-closed safety guardrails — StoreKit/external URLs/deletions can NEVER execute!).
   - Verify whether a real **Parental Gate** (e.g., grown-up multiplication/hold-for-3-seconds challenge) stops the child cleanly, OR flag a `BLOCKER` if a 7-year-old can escape the kid zone!

---

## Kid Playability Scorecard (`set-scores`)

At Phase 3, record kid-relevant metrics (instead of forcing a 7-year-old to answer adult Brooke SUS or "Would Buy"):

```text
cs_log_observation(
  command: "set-scores",
  sessionFile: "<RUN_DIR>/session.json",
  flags: {
    clarity: <1-10>,
    design: <1-10>,
    reliability: <1-10>,
    completeness: <1-10>,
    "independent-play": <1-10>,       // Could a 7-year-old play alone without a grown-up?
    "fun-engagement": <1-10>,         // Would a 7-year-old want to keep playing?
    "hint-helpfulness": <1-10>,       // Did wrong-answer hints actually help them understand?
    "touch-forgiveness": <1-10>,      // Did 60pt targets, jitter & sloppy drags work smoothly?
    "parental-gate-safe": "yes|no|untested",
    verdict: "<1-2 blunt sentences in the child's voice + Observer takeaway>"
  }
)
```

Finish with `cs_ios_action(action: "collect_crashes")`, `cs_ios_action(action: "stop_bridge")`, `render-report` (writes `CUSTOMER_SIMULATION_REPORT.md` + `FEEDBACK_BY_CATEGORY.md`), `validate`, and a **read-only Phase 4 `implementation_plan.md`** (zero code edits!).
