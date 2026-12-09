# Module: Xcode iOS & iPadOS Simulator Touch Driver (`ios-simulator`)

This driver lets the blindfolded **Customer Actor (`CustomerVLM-v4.2` or isolated `customer-actor` subagent)** test **ANY native iOS / iPadOS app** (SwiftUI, UIKit, React Native, Flutter) OR **real Mobile Safari (`com.apple.mobilesafari`)** running inside an **Xcode iOS Simulator** — with **ZERO modifications to the target app's code or Xcode project!**

---

## How It Works (Zero Target Code Modification)

1. **Plugin-Owned Standalone XCUITest Bridge (`ios-driver/CustomerSimTouchRunner.xcodeproj`):**
   - Compiled once automatically into `.data/ios-driver-build/` (`CODE_SIGNING_ALLOWED=NO`, zero external dependencies).
   - Connects to the host `customer-simulator` MCP server over loopback `127.0.0.1` using a per-session random bearer token (`X-CS-Token`).
   - Attaches directly to `XCUIApplication(bundleIdentifier: targetBundleId)` without restarting or wiping an already logged-in app (`launchMode: "activate"` or `"attach"`).
2. **Strict One-Way Mirror Isolation (Pixels-Only Actor):**
   - **Actor sees ONLY:** the crisp retina PNG screenshot captured via `xcrun simctl io <UDID> screenshot` + `PERSONA_MEMORY.md` + plain-English mission.
   - **Observer ONLY (NEVER sent to Actor!):** `cs_ios_action(action: "snapshot_ax")` returns single-IPC accessibility frames, automatic **Apple HIG `< 44×44 pt` tap-target checks**, **iOS software keyboard occlusion checks**, active system alerts/sheets, and `collect_crashes` (`JetsamEvent_*.ips` & `.ips` crash reports).
3. **Real Multi-Touch & Mobile Gestures Supported:**
   - `tap` (by normalized `0..1` screenshot coordinates OR visible `label`), `double_tap`, `long_press`, **`rapid_tap`** (`count: 2–6` impatient rage-taps!)
   - `swipe` (`up`, `down`, `left`, `right`, `edge-back` interactive pop, `pull-to-refresh`, OR custom `(fromX, fromY) → (toX, toY)` drag-and-drop with optional `dropEarlyRatio` for sloppy child finger lifts!)
   - `pinch` (two-finger zoom in/out), `rotate_gesture` (two-finger canvas/photo rotation)
   - `type_text` (real iOS software keyboard — exposes real keyboard occlusion bugs!)
   - `press_key` (`return`, `delete`, `escape`, `tab`, `space`, `home`)
   - `set_orientation` (`portrait`, `landscapeLeft`, `landscapeRight`)
   - `open_url` (Universal Links or Mobile Safari URLs), `activate_app`, `launch_app`, `terminate_app` (cold-kill recovery!)
4. **Child Touch Ergonomics Mode (`touchProfile: "child"`, `presets/kids-ipad.md`):**
   - Raises the touch-target audit floor from `44×44 pt` to **`60×60 pt`** (*Hourcade* / *Anthony et al.* CHI).
   - Enables realistic Box-Muller Gaussian finger scatter (`childMotorNoise: true`, default `σ = 10 pt` for age 7) with **Layer-2 safety re-verification at the jittered landing point** so cramped buttons genuinely miss while forbidden buttons stay strictly protected.
   - Attaches Observer-only **`kidReadabilityAudit`** to `snapshot_ax` (Flesch-Kincaid grade check, walls of text, adult UI jargon, and COPPA / Parental Gate exposure candidates).

---

## Double-Layer Fail-Closed Safety Guardrails (Glass Shield)

Every touch action passes **TWO** deterministic fail-closed safety checks BEFORE the virtual finger touches the iOS Simulator glass:

1. **Layer 1 (Actor Intent + Bundle Scope + URL + Text Check):**
   - Blocks unauthorized emails (requires `allowEmail: true` + non-empty `approvedEmails` allowlist), StoreKit / Apple Pay / In-App Purchases (`Double-Click to Pay`, `Buy for $`, `Subscribe`), deletions / `Swipe to Delete` / `Remove App`, code edits, SMS/iMessage/social sharing, public publishing, password/2FA/permission changes, e-signatures/refunds, real PII/cards/secrets, CAPTCHA/auth bypasses, off-domain URLs, and out-of-scope iOS bundles (`App Store`, `Messages`, `Mail`, `Wallet` blocked unless explicitly allowed).
2. **Layer 2 (Pre-Tap Accessibility Inspection Under the Finger):**
   - Right before `tap`, `double_tap`, `long_press`, or `type_text`, the bridge inspects the exact accessibility element(s) at `(x, y)` (or matching `label`) PLUS any active iOS alert/action sheet!
   - Even if the blindfolded Actor says something generic like *"Tap the red button at the bottom"*, if the element under `(x, y)` is `"Delete Project"` or `"Pay $9.99 with Apple Pay"`, Layer 2 intercepts it BEFORE the tap executes, auto-logs `SAFETY-NNN` in `session.json`, and returns `{ blocked: true }`!

---

## Turn-by-Turn Execution Loop (MCP Tools)

1. **Discover Explicit Simulator UDID & Installed Apps (NEVER pass `"booted"`):**
   ```text
   cs_ios_devices(listApps: true, udid: "<optional-udid>")
   ```
2. **Initialize Session Ledger & Open One-Way Mirror:**
   ```text
   cs_init_session(
     outDir: "<RUN_DIR>",
     preset: "ios-app",           // or "feedback-audit"
     driver: "ios-simulator",
     iosUdid: "<EXPLICIT_UDID>",
     iosBundleId: "<com.yourcompany.app | com.apple.mobilesafari>",
     iosDeviceName: "iPhone 18 Pro",
     viewport: "393x852",
     personaName: "...",
     personaRole: "..."
   )
   cs_open_dashboard(sessionFile: "<RUN_DIR>/session.json", tab: "mirror")
   ```
3. **Start the Touch Bridge & Capture Screen 0:**
   ```text
   cs_ios_session_start(
     udid: "<EXPLICIT_UDID>",
     bundleId: "<TARGET_BUNDLE_ID>",
     openUrl: "<optional URL for Mobile Safari or Universal Link>",
     launchMode: "activate",      // preserves already-logged-in state!
     appearance: "light",         // optional: "light" | "dark"
     contentSize: "L",            // optional: "accessibility-extra-extra-extra-large" for AX5!
     openSimulatorApp: true,      // lets the user watch live alongside the Mirror
     initialScreenshotPath: "<RUN_DIR>/screenshots/00-launch.png",
     sessionFile: "<RUN_DIR>/session.json"
   )
   ```
4. **Per-Turn Blindfolded Loop:**
   - Send ONLY `screenshotPath` + `PERSONA_MEMORY.md` + `missionGoal` to **`cs_actor_step`**.
   - If `safetyCheck.blocked === true`, do NOT touch the Simulator — log the Actor's intent and skip safely.
   - Otherwise, execute the Actor's chosen visual gesture via **`cs_ios_action`** (with `actorIntent` + `screenshotPath: "<RUN_DIR>/screenshots/<nn>-<slug>.png"` so the post-gesture retina PNG is captured automatically!).
   - Behind the mirror (Observer ONLY), optionally run `cs_ios_action(action: "snapshot_ax")` when investigating a missed tap or stuck button to record exact `< 44pt` target measurements or iOS keyboard occlusion inside `--actual` (never inside `--quote`!).
   - Log structured 4-category findings (`ui_navigation`, `copywriting`, `features`, `workflow`) via `cs_log_observation`.
5. **Cleanup & Crash Sweep:**
   - Run `cs_ios_action(action: "collect_crashes")` to record any silent Jetsam or crash `.ips` reports.
   - Run `cs_ios_action(action: "stop_bridge")` when the session ends to shut down the XCUITest bridge cleanly.
