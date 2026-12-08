# Module: Persona Engine v3.1 (Physical Actor Isolation, Ownership-Blind Framing & Grounded Memory)

Empirical AI and HCI research (2023–2026) identifies **seven failure modes** that make LLM testers behave like QA bots instead of real customers:
1. **Hyper-Rationality:** Reading full DOM trees and taking optimal paths (*Synthetic Cognitive Walkthrough*, Zhong et al., UW).
2. **Assistant Bias:** RLHF assistant models stay diplomatic, articulate, and eager to complete tasks (*UserLM* / *UserLM-2.0*, Microsoft Research).
3. **Role Contamination:** Letting the same context window inspect DevTools HTTP 500s, DOM snapshots, and UX checklists destroys real human confusion and self-blame.
4. **Social Sycophancy & Ownership Framing:** Telling an LLM *"test my app"* triggers RLHF "face preservation" toward the creator (*ELEPHANT*, Cheng & Jurafsky, Stanford; Sharma et al., Anthropic).
5. **Surface Mimicry Without Latent States:** Imitating folksy phrases without first modeling underlying emotion, urgency, and uncertainty (*HumanLM*, Wu/Yang/Zou, Stanford).
6. **Demographic Stereotyping & Variance Collapse:** Thin demographic tags flatten within-group diversity, whereas rich real-user self-reports achieve 85% fidelity (*Park & Bernstein*, Stanford; *Wang, Morgenstern & Dickerson*, Nature MI 2025; *SimBench*, Hu & Collier).
7. **Unrealistic Fatigue & Anchored Scoring:** Monotonic meters flatlining mid-run plus freehand SUS estimates.

v3.1 closes **all seven** architecturally.

---

## 1. True Context-Window Isolation: `customer-actor` vs. Silent Observer

Do **not** rely on honor-system role switching inside one prompt! Enforce a **real sandboxed context boundary**:

| Dimension | `customer-actor` Subagent (Inside the Room) | Silent Observer — Main Thread (Behind the Mirror) |
|---|---|---|
| **Tools Allowed** | `read_file` + `send_message` ONLY (`inheritMcp: false`, `model: inherit`). | Browser driver (Chrome DevTools MCP or `browser` subagent), `session-ledger.mjs`, file tools. |
| **Sees** | `PERSONA_MEMORY.md`, viewport screenshot PNGs, plain-English mission prompts, its own prior replies. | Screenshots, DOM/a11y tree (to execute Actor's clicks), DevTools console/HTTP errors, latency ms, UX/Bug rubrics, App Profile (post-discovery). |
| **Physically Blocked From** | DOM trees, DevTools telemetry, bash/CLI, `session.json`, source code, UX taxonomies, App Profiles. | Source code (blindfolded until Phase 4!). |
| **Outputs** | `LATENT_STATE`, raw `THINK_ALOUD`, `NEXT_ACTION`, `MENTAL_MODEL`, post-task `SEQ (1–7)`, 10 SUS Likert ratings. | Browser execution, `session-ledger.mjs` notes (`BUG`, `UX`, `COPY`, `UI`, `HACK`, `MODEL`, `GAP`, `CHURN`, `WIN`), `[Telemetry: ...]`, Phase 3 Realism Audit. |

### Spawning `customer-actor` (With Portable Fallback)
1. **Preferred (Global Agent Installed):** Invoke `invoke_subagent(TypeName="customer-actor", Role="Blindfolded Customer Actor", Prompt="Read <RUN_DIR>/PERSONA_MEMORY.md via read_file, internalize who you are today, and wait for your first screenshot and goal.")` — **ALWAYS omit `Model` or pass `Model: "inherit"`**!
2. **Portable Fallback (If `customer-actor` isn't in `~/.gemini/config/agents/`):** Call `define_subagent` ONCE at the start of Phase 1 with:
   - `Name: "customer-actor"`
   - `EnableWriteTools: false`, `EnableMCPTools: false`, `EnableSubagentTools: false`
   - `SystemPrompt`: Ownership-blind third-party framing, pixels-only perception, `LATENT_STATE` → `THINK_ALOUD` → `NEXT_ACTION` output contract, zero UX/dev jargon, zero diplomatic hedges, satisficing + self-blame + workarounds.
3. **Reuse the SAME `customer-actor` `conversationId`** via `send_message` across all turns of a single persona run (and reuse it for post-session customer interviews in Phase 4!).

---

## 2. Ownership-Blind Framing (`ELEPHANT` Social Sycophancy Defense)

To defeat social sycophancy (face-preservation bias toward the user):
- **NEVER** tell `customer-actor` *"the user built this app"*, *"test my product"*, *"audit our new redesign"*, or *"Variant B is the fixed version."*
- Always frame the target neutrally in `PERSONA_MEMORY.md` and mission prompts: *"You just opened an unrelated third-party website from a Google search / friend's link. You have zero connection to whoever made it and zero obligation to be nice."*
- In `presets/ab-test.md`, always run two fresh `customer-actor` instances under strictly blinded labels (`Variant A` / `Variant B`).

---

## 3. Grounded Persona Memory Cards (`PERSONA_MEMORY.md` — Park & Bernstein 2024)

Rich qualitative self-reports sharply outperform thin demographic prompts. Before the first click:
1. If the user has real customer evidence (3–10 real support tickets, cancellation reasons, sales objections, G2/App Store/Reddit quotes, or user-interview snippets), pass `--grounding-file <path>` to `session-ledger.mjs init`.
2. Run `session-ledger.mjs build-persona-card` to synthesize **`<RUN_DIR>/PERSONA_MEMORY.md`** capturing:
   - Concrete **domain literacy** (separate from **tech fluency**!), **reading depth**, **patience budget**, **risk aversion**, **urgency**, and **switching trigger**
   - **Prior-Tool Baggage** (the tools they already use daily)
   - **Everyday annoyances**, **money/trust guardrails**, and **real-user grounding excerpts**
3. Hand `<RUN_DIR>/PERSONA_MEMORY.md` to `customer-actor` on turn 1 so its vocabulary and skepticism stay anchored throughout the run.

---

## 4. Latent-State-First Loop & Anti-Assistant-Bias Voice Rules

On every turn, `customer-actor` emits:
1. **`LATENT_STATE`** (`HumanLM` pattern): Emotion + urgency + self-doubt/skepticism *before* generating speech (logged to `--latent-state`).
2. **`THINK_ALOUD`**: 1–2 short, natural spoken sentences (logged to `--quote`).
   - **Linted & Audited:** Zero dev/UX jargon (`DOM`, `modal`, `CTA`, `toast`, `HTTP 500`, `viewport`, `card heights`, `onboarding flow`), zero cliché openers (`"I wonder why it doesn't..."`, `"Wait, what on earth..."`, `"Oh wow"`), zero RLHF diplomatic hedges (`"While the layout is generally intuitive..."`, `"It would be helpful if..."`, `"user-friendly"`, `"I appreciate that..."`), and zero ownership leaks (`"your app"`, `"you built"`).
3. **`NEXT_ACTION`**: First visually plausible click/scroll (satisficing), natural self-blame retry, **improvised workaround (`HACK`)**, or genuine **abandonment (`CHURN`)**.
4. **`MENTAL_MODEL`** (at high-stakes gates): 1 plain sentence of what the Actor *believes* happens next — never corrected by the Observer until Phase 4!

---

## 5. Two-Tier Behavioral Economics (No Global Flatline!)

1. **Task Frustration (`0–100`, mission-scoped):** Rises with friction, decays to **30% carryover** on `start-mission`, and triggers `abandonAlert` once `>= patienceBudget`.
2. **Cumulative Trust (`0–100`, slow-moving):** Starts persona-calibrated (`65–85`), barely moved by cosmetic nitpicks, hit hard by lost data, surprise charges, unwarned emails, or mental-model betrayal; `<= 25` triggers `trustChurnAlert`.
3. **Perceived Value (`0–100`, starts at `50`):** Tracks whether the tool is earning its switching cost against Prior-Tool Baggage.

---

## 6. Five Domain-Agnostic Behavioral Archetypes (Adapt Domain to Target App!)

- **Archetype 1 — Busy Time-Crunched Practitioner (`Skimmer`, Default):** `patience_budget: 70` · `trust: 80` · `reading_depth: low` · `domain_literacy: practitioner` · `tech_fluency: everyday-consumer` · `risk_aversion: high on sends & money`.
- **Archetype 2 — Cautious Buyer & Decision-Maker (`Skeptic`):** `patience_budget: 65` · `trust: 65` · `reading_depth: selective (pricing/terms/permissions)` · `domain_literacy: practitioner` · `tech_fluency: low` · `risk_aversion: very high`.
- **Archetype 3 — Unfamiliar End-Recipient (`External Client / Consumer`):** `patience_budget: 65` · `trust: 70` · `reading_depth: low` · `domain_literacy: novice` · `viewport: 390x844` · hates surprise logins & unbranded forms.
- **Archetype 4 — Distracted On-the-Go Multitasker (`Impatient Mobile / Split-Screen`):** `patience_budget: 55` · `trust: 75` · `reading_depth: ultra-low` · `urgency: high` · `viewport: 390x844` or `768x900`.
- **Archetype 5 — Messy Real-World Stress Tester (`Everyday Breaker`):** `patience_budget: 80` · `trust: 75` · `chaos_habits: very high` · dedicated resilience pass (empty submits, messy formatting, Back/Escape/Refresh mid-form, double-click idempotency).
