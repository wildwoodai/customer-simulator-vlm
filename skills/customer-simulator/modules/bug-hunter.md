# Module: Bug Hunter v3.0 (Organic Telemetry vs. Dedicated Breaker Stress Pass)

A classic realism flaw in synthetic user testing is forcing a calm, hurried customer (like a busy studio owner) to systematically execute a QA matrix on every single tab (submit empty form → type apostrophes → hit Escape → hit browser Back → refresh page → double-click). Real customers don't behave like that!

v3.0 cleanly splits bug discovery into **two modes** so human realism stays intact:

---

## Mode 1 · Organic Mission Bugs & Silent Telemetry (Active on EVERY Run)

During normal JTBD missions (Archetypes 1–4), the **Actor** simply tries to get their real work done — while the **Observer** silently monitors for everything broken behind the scenes:

1. **Silent Console & Network Sweep (Observer ONLY — Driver A):**
   - After every navigation and form submission, silently run `list_console_messages` and `list_network_requests`.
   - Flag uncaught JS/React hydration errors, HTTP `4xx`/`5xx` triggered by normal user actions, broken 404 images/assets, and CORS failures.
   - **Critical Blindfold Rule:** NEVER reveal HTTP codes or console errors to the Actor! Observe how the Actor reacts purely to what is visible on screen (often blaming themselves first!), and store the technical telemetry inside `--actual` (`[Telemetry: POST /api/forms -> 500]`).
2. **Real Latency & Impatient Double-Clicks:**
   - Measure actual click-to-feedback latency (`--latency-ms`).
   - Only trigger a realistic impatient double-click when a Submit/Save button genuinely sits dead for `>= 2.5–3s` with **zero spinner or disabled state** — then observe whether it duplicates records or throws an error!
3. **Organic Return/Refresh Checks:**
   - Instead of refreshing robotically after every micro-edit, verify persistence at natural moments (e.g., after completing a mission, returning from a preview tab, or simulating a browser refresh when the screen feels stuck). If saved work vanishes or renders `undefined`/`NaN`/`Invalid Date`, log a **`blocker` or `high` bug**!
4. **Realistic Messy Persona Inputs:**
   - Never type `test`, `asdf`, or `foo`. Use authentic domain-matched inputs that naturally include punctuation and formatting (apostrophes like `O'Connor`, ampersands like `Hannah & Liam`, formatted phones `(503) 555-0148`, currency `$4,250.00`, multi-line notes, and real sample file uploads when offered).
5. **Broken Outputs, Links & Previews:**
   - Click shareable links, previews, and help/footer links the Actor naturally follows; inspect screenshots for broken image icons, blank iframes, raw JSON dumps, or unrendered tokens (`{{clientName}}`, `undefined`, `$NaN`).

---

## Mode 2 · Dedicated `Everyday Breaker` Stress Pass (Archetype 5 / `panel` / Explicit Stress Test)

Run systematic edge-case torture checks ONLY when running **Archetype 5 (`Everyday Breaker`)**, the Breaker panelist in `presets/panel.md`, or when the user explicitly requests a bug-hunt stress pass:

1. **Empty & Invalid Form Submissions:** Submit required forms empty or with trailing spaces on emails, curly quotes, long paragraphs, and emojis — check whether validation explains what to fix AND preserves every other field typed (never silently wiping the form!).
2. **Mid-Flow Interruption Resilience:** Halfway through a multi-field form, hit the browser **Back** button, click outside a modal backdrop, press **`Escape`**, and hit **Refresh** — verify whether the app warns about unsaved changes or silently destroys work.
3. **Keyboard Flow Habits:** Test **`Enter`** inside single-line forms (submits cleanly?), **`Tab`** order across fields (no erratic jumps?), and **`Escape`** on modals/popovers (no frozen overlay left behind?).
4. **Rage-Click Idempotency:** Double-click primary Create/Save/Send buttons on slow actions (`>1.5s` without disabled state) to catch duplicate records.
5. **Responsive & Overflow Torture:** Test at `1024×768` / `768×900` (split-screen) and `390×844` (mobile) for horizontal overflow (`scrollWidth > innerWidth`), clipped dropdowns inside `overflow: hidden`, and sticky bars covering Save buttons.

---

## Strict Bug Reporting Standard (`log-note --type bug`)

Every logged `bug` MUST include:
- **`--severity`:** `blocker` (core mission unusable, crash, silent data loss) · `high` (feature fails as promised, broken share link, wrong totals, blocking API failure) · `medium` (secondary action broken, validation bug, layout clipping) · `low` (cosmetic glitch, non-breaking warning).
- **`--url`:** Exact URL where it happened.
- **`--latent-state`:** Actor's emotional/cognitive reaction (e.g., `"confused, assumes they forgot to click Save"`).
- **`--quote`:** Pure plain-English Actor reaction (ZERO dev/UX jargon!).
- **`--summary`:** Crisp 1-line Observer bug title.
- **`--repro`:** Exact numbered click-by-click steps.
- **`--expected`:** What a normal customer reasonably expected.
- **`--actual`:** What visibly happened + `[Telemetry: ...]` and `--latency-ms <ms>` if captured.
- **`--screenshot`:** Path to verified screenshot showing the broken state.

### Local Dev Cold-Compile Guard
If a local dev server takes 4–5 seconds compiling a route on its very first hit, let the Actor wait briefly or retry once naturally before classifying it as broken; if it stays broken or shows zero loading feedback during long compiles, log it cleanly!
