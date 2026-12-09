# Preset: `ios-app` — Real Touch-Based iOS & iPadOS Simulator Customer Audit (4-Category Report)

**Goal:** Put a blindfolded everyday customer (`CustomerVLM-v4.2` or isolated `customer-actor` subagent) onto a **real Xcode iOS or iPadOS Simulator** — testing either a **native SwiftUI/UIKit app** OR a **web app inside real iOS Mobile Safari** — using genuine touch gestures (`tap`, `double_tap`, `long_press`, `swipe`, `pinch`, `rotate_gesture`, iOS software keyboard) and delivering the full **4-Category Feedback Report (`FEEDBACK_BY_CATEGORY.md`)**:

- **A · UI & Navigation** (thumb reach, `< 44×44 pt` tiny targets, gesture discoverability, iOS keyboard covering Save/Next buttons, Dynamic Island / Safe Area clipping, portrait vs. landscape layout, wrong turns, SEQ `1–7`)
- **B · Copywriting & Directions** (did they understand button labels, onboarding copy, permission prompts, paywall wording, and error alerts?)
- **C · Features & Sub-Features (`MISSING` vs. `UNFOUND`)** (features they expected on mobile — e.g., undo/redo, quick photo import, pinch-to-zoom, share/export preview — plus where they looked and any improvised workarounds!)
- **D · Workflow Expectations (`Clicked/Tapped X → Expected Y → Got Z`)** (exact screen/tab/sheet, what they tapped or swiped, what they expected BEFORE the gesture via pre-tap probes, and what actually happened!)

---

## Setup Checklist

1. **Pick Explicit Simulator UDID & Target App:**
   - Call `cs_ios_devices()` to list available iPhones & iPads (booted devices shown first).
   - Confirm whether the user wants:
     - **Native iOS / iPadOS app** (`bundleId`, e.g., `com.company.app` — uses `launchMode: "activate"` by default so existing logged-in state & sample data stay intact!), OR
     - **Real Mobile Safari web app** (`bundleId: "com.apple.mobilesafari"` + `openUrl: "https://..."`).
2. **Choose Persona(s) & Missions:**
   - Single-customer default: **Archetype 4 (`Impatient Mobile Customer`, `patience_budget: 55`, one-handed thumb skimmer)** or **Archetype 1 (`Busy Small-Business Owner`, `patience_budget: 70`)**.
   - Optional **3-Customer Touch Panel** (`ios-app panel`): e.g. hurried phone user (`iPhone`), cautious older adult (`iPad` or `Dynamic Type AX5` large text!), and first-time recipient/newcomer.
3. **Confirm Hard Safety Locks:**
   - All **11+ fail-closed safety guardrails** are active automatically (Layer 1 intent check + Layer 2 pre-tap accessibility glass shield): no Apple Pay / StoreKit purchases, no deletions / swipe-to-delete, no unauthorized emails (allowlist-only), no SMS/iMessage/social posts, no code edits, and strict `allowedBundleIds` scope lock.

---

## Touch-Specific Real-World Probes (Observer Behind the Mirror)

Run 3–6 realistic customer JTBD missions via `start-mission`, following [modules/ios-simulator-driver.md](../modules/ios-simulator-driver.md):

1. **First-Impression & Thumb-Zone Wayfinding:**
   - Capture Screen 0 BEFORE touching anything. Does the customer immediately know what to tap first?
   - Watch for unreachable top-corner icons on tall iPhones, cramped `< 44×44 pt` icons (verified silently via `snapshot_ax`), and ambiguous icon-only toolbars with zero text labels.
2. **Pre-Tap Expectation Probes (Category D — `Tapped X → Expected Y → Got Z`):**
   - Before high-stakes or ambiguous controls (export, share, save, filter, icon-only toolbar buttons, swipe gestures, paywall gates), pass `comprehensionProbe` to `cs_actor_step`:
     > *"Before you tap or swipe that, what do you expect to happen next?"*
   - Execute via `cs_ios_action` and compare actual outcome (`Z`) vs. pre-tap expectation (`Y`). Log every mismatch as `type: "workflow_mismatch"`, `--feedback-category workflow`, with `--location`, `--clicked`, `--expected-outcome`, `--got-outcome`!
3. **iOS Software Keyboard & Sheet Collision Check:**
   - Whenever the customer types into a search bar, form, or caption box (`action: "type_text"`), check whether the iOS software keyboard covers the primary Submit/Done button or traps the user with no obvious keyboard-dismiss gesture!
4. **Gesture Discoverability & Multi-Touch (`swipe`, `pinch`, `rotate_gesture`, `long_press`, `edge-back`):**
   - Notice when a feature *exists* behind a hidden swipe, long-press, or two-finger pinch that a normal person never discovers (`--feature-status unfound`, `--where-looked "..."`)!
   - On canvas/photo/map screens, test natural `pinch` and `rotate_gesture` / drag interactions when the customer naturally tries them.
5. **Optional Accessibility & Stress Pass (Observer-Initiated):**
   - If requested (or on panelist 2), test **Dark Mode**, **Landscape rotation (`set_orientation`)**, or **Dynamic Type `AX5`** (`contentSize: "accessibility-extra-extra-extra-large"`) to see if real customers with larger phone text get cut-off buttons or unreadable overlays!
6. **Silent Reliability Check:**
   - Call `cs_ios_action(action: "collect_crashes")` at the end of the session to catch silent Jetsam kills or crashes, then `stop_bridge`.

---

## Deliverables (Phase 3 & Read-Only Phase 4)

1. Run `cs_actor_sus_and_critic`, `set-scores` (10-item Brooke SUS), `render-report`, and `validate`.
2. Deliver both:
   - **`FEEDBACK_BY_CATEGORY.md`** — Cleanly grouped by **A · UI & Navigation**, **B · Copywriting & Directions**, **C · Features (`MISSING` vs. `UNFOUND`)**, and **D · Workflow Expectations (`Tapped X → Expected Y → Got Z`)** plus Safety Guardrail Log (`SAFETY-NNN`).
   - **`CUSTOMER_SIMULATION_REPORT.md`** — Full narrative timeline, meters, SEQ/SUS, and screenshots.
3. In Phase 4 (unless `audit-only`), write a **read-only `implementation_plan.md` artifact** — **NEVER modify any Swift/app source code during a simulator run!**
