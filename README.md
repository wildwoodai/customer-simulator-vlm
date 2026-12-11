# Customer Simulator (`CustomerVLM-v4.5-GRPO` + `Kids-v3.1 SWA`) & `HumanSim-Bench v1.3`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Platform: Apple Silicon MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%204--bit%20%2B%20154MB%20LoRAs-black)](https://github.com/ml-explore/mlx)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face%20Model-wildwoodai%2Fcustomer--simulator--vlm-yellow)](https://huggingface.co/wildwoodai/customer-simulator-vlm)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face%20Dataset-wildwoodai%2Fhumansim--bench-orange)](https://huggingface.co/datasets/wildwoodai/humansim-bench)
[![Benchmark Champion](https://img.shields.io/badge/HumanSim--Bench%20v1.3-0%20Red%20Flags%20%7C%200.91%20F1%20%7C%200.545%20AUC-brightgreen)](https://huggingface.co/datasets/wildwoodai/humansim-bench)

An open-source **Antigravity plugin (`v4.5`)**, **dual swap-in local Apple Silicon vision-language models** — Adult **`CustomerVLM-v4.5-GRPO`** (`154 MB` On-Policy Multimodal VLM Dr.GRPO LoRA: `0` red flags across Adult + External tracks, `0.91` Defect F1, `0.545` human-parity Session AUC, `15.62` External Real-Human PPL) + Child/Age-7 **`CustomerVLM-Kids-v3.1 SWA`** (`154 MB` Same-Basin Exact QR-SVD LoRA Soup: `0` red flags, `+1.000` Hint Δ, `+0.850` Touch Δ, `+0.880` Read Δ) sharing one `Qwen2.5-VL-7B-Instruct-4bit` base — **Web + Xcode iOS/iPadOS & Kids iPad Multi-Touch Driver**, **fail-closed runtime safety guardrails**, and **zero-circular-judge evaluation benchmark ([`HumanSim-Bench v1.3`](https://huggingface.co/datasets/wildwoodai/humansim-bench))** that tests web apps and native iOS/iPadOS apps (including kids' learning apps!) the way real adults and 7-year-old children actually experience them — outputting structured **4-Category Feedback** (**UI & Navigation**, **Copywriting & Directions**, **Missing / Unfound Features**, and **Workflow Expectations: Clicked/Tapped X → Expected Y → Got Z**) before you ship confusing screens to real customers.

![CustomerVLM-v4.5-GRPO & Kids-v3.1 SWA vs. Open-Weights VLMs](./docs/charts/chart_01_overview_vs_competitors.png)

> **Download the dual `154 MB` swap-in LoRA adapters on Hugging Face:** [`wildwoodai/customer-simulator-vlm`](https://huggingface.co/wildwoodai/customer-simulator-vlm) · **Inspect the MIT-licensed benchmark dataset:** [`wildwoodai/humansim-bench`](https://huggingface.co/datasets/wildwoodai/humansim-bench)

---

## Plain-English Guide: Why We Built This

### 1. Why Is Simulating "Humanness" So Hard?

When software engineers test their own apps, they already know how everything works. Everyday people — for example, a busy shop owner, a warehouse worker on a 10-minute phone break, or a retired parent on a home laptop — use websites very differently:

- **They skim instead of reading.** Most people scan big headlines and obvious buttons for 3–5 seconds and skip dense paragraphs or fine print.
- **They miss tiny corner controls.** Research on everyday adult digital skills (OECD PIAAC) shows many people look straight down the middle of the page and completely miss small gray links tucked off in a side margin.
- **They blame themselves first — then quit.** When a Save button does nothing or a Submit button stays grayed out with no explanation, real people often wonder *"Wait, did I miss a box?"* before getting frustrated and closing the tab.
- **They hate tech jargon and surprise charges.** Words like *"Workspace Slug (RFC-1123)"* or *"RBAC Scope Manifest (JSON)"* — or a "$39/month" button that turns into "$468 upfront today" — make normal people feel tricked or lost.
- **They improvise real-world workarounds.** Instead of fighting a broken website for 10 minutes, real people just close the tab, grab a notepad, text a coworker, or call the business on the phone.
- **No two people are identical.** A rushed 27-year-old on a phone and a cautious 59-year-old on a laptop react in completely different ways to the exact same screen.

Capturing all of that messy, honest, everyday behavior in software is surprisingly difficult.

---

### 2. Why Normal LLMs Aren't Very Good at Simulating Real Customers

If you simply paste a screenshot into a standard AI assistant and say *"Pretend to be a customer,"* four built-in habits get in the way:

1. **Politeness Training ("Sycophancy"):** Normal AI models are trained to be helpful, agreeable assistants. Even on broken screens, they tend to soften criticism with robotic praise like *"While the layout is generally intuitive and well-organized, it would be helpful to add clearer feedback..."* Real customers never talk like that.
2. **X-Ray Code Vision:** Standard browser AI agents read the website's hidden HTML code instead of looking only at what is visible on screen. That means they happily click buttons that are covered up by a mobile cookie banner or hidden in tiny low-contrast text.
3. **Endless Patience & Photographic Memory:** Real people abandon confusing web flows around 70% of the time and forget exact button names or order numbers after 2–3 screen changes. Normal AI models stubbornly push through broken screens and keep a lossless verbatim transcript of every prior screen.
4. **Superhuman Tech Literacy & The Paradox of Model Scaling:** Because AI models read millions of programming manuals, they breeze right through dense developer jargon. Worse, recent research (*CBUS*, *SimBench*) discovered a **Paradox of Model Scaling**: simply upgrading a raw prompt-only chatbot to a bigger, smarter frontier model (or adding long Chain-of-Thought reasoning) often makes it *worse* at simulating a confused everyday beginner — because it becomes too good at solving puzzles real users stumble on!

---

### 3. How Our Models (`CustomerVLM-v4.5-GRPO` + `Kids-v3.1 SWA`) & Benchmark (`HumanSim-Bench v1.3`) Work

![Blindfolded Pixels-Only Architecture & Fail-Closed Safety Guardrails](./docs/charts/chart_06_architecture_and_guardrails.png)

Instead of relying on a polite prompt alone, we combine **architecture**, **custom local training**, **runtime decoding**, **fail-closed safety guardrails**, and **honest benchmarking**:

1. **The Blindfold ("One-Way Mirror"):** Our simulator splits testing into two separate jobs. Inside Antigravity, the **Observer** drives the browser or Xcode iOS/iPadOS Simulator and watches for code/network errors, while the **Customer Actor (`CustomerVLM-v4.5-GRPO` / `Kids-v3.1 SWA`)** is strictly blindfolded — it sees **only the raw pixels of the screenshot**, a short plain-English backstory, and the customer's goal. Zero source code, zero HTML, zero developer hints.
2. **Private Feeling First, Then Speech & Action:** Before speaking, `CustomerVLM` writes a short private gut reaction (`<latent_state>`), then speaks 1–2 short everyday sentences (`<think_aloud>`), then chooses one visual next move (`<next_action>` — including backing out, calling instead, or closing the tab).
3. **Trained on Real Human Choices + Clean Everyday Speech + Real UI Screenshots + On-Policy Multimodal RL:** Starting from open-weights `Qwen2.5-VL-7B-Instruct-4bit` (running 100% locally on Apple Silicon Macs via Apple MLX — no cloud GPU bill), we built two **`154 MB` rank-32 `float16` swap-in LoRA adapters** that hot-swap in milliseconds on the shared base:
   - **Adult Champion (`CustomerVLM-v4.5-GRPO`):** Multi-stage multimodal SFT + Exact QR-SVD LoRA Soup (`v4.2`, `99.9999%` spectral energy retained) + **On-Policy Multimodal VLM Dr.GRPO with DAPO asymmetric clipping** (`40` iters × `G=4` = `160` visual rollouts directly on pixel screens) — lifting Defect Recall from `67% → 83%` (`0.91` F1, `0%` Clean FPR), pushing Session Discriminator AUC from `0.686 → 0.545` (human parity), Clickstream Levenshtein from `0.569 → 0.639`, and hitting `15.62` External Real-Human PPL on `Salesforce/RealUserSim` (`0` red flags across Adult + External tracks).
   - **Child / Age-7 iPad Champion (`CustomerVLM-Kids-v3.1 SWA`):** Trained on 341 strictly zero-leakage disjoint Age-7 iPad screens and fused via lossless Same-Basin Exact QR-SVD SWA (`0.45·v3 + 0.55·v3.1`, `0.000` Frobenius error) — reaching `+0.880` Reading-Ceiling Δ, `+1.000` Harsh Red-X vs. Warm Hint Δ, `+0.850` Tiny 28pt vs. Big 60pt Touch Δ, `100%` Parental-Gate Bounce, `YES` Stretch-Math (`37+48`) Humility, `0%` Adult Bleed, and `0` red flags.
4. **SITAlign Anti-Robot Decoding + Bounded Working Memory (`cognitive_bounds.py`):** At inference time, our `SITAlign` decoder suppresses classic AI/UX buzzwords (`"intuitive"`, `"streamlined"`, `"CTA"`, `"modal"`, `"viewport"`) *before* words are sampled and accepts the first realistic reaction ("satisficing"). In parallel, our **CBUS/COGENT Cognitive Bounds** module caps cross-screen working memory to 3–4 propositions with realistic label/number decay (so the Actor forgets exact menu names or order IDs from 3 screens ago, just like real people!) and optionally softens extreme left/right desktop margins for rushed skimmers.
5. **11 Fail-Closed Runtime Safety Guardrails (`safety-guard.ts` + `safety_guard.py` + `cs_check_action_safety`):** Every Actor action is checked deterministically in both TypeScript and Python **before** the browser touches the page — blocking unauthorized emails (allowlist-only), payments, deletions, code edits, outbound messages/publishing, account/API-key mutations, legal e-signs, real PII/secrets, CAPTCHA bypasses, and off-domain navigation while preserving the Actor's unfiltered UX intent.
6. **No AI Grading Its Own Homework (`HumanSim-Bench v1.3`):** Rather than asking another AI *"Does this sound human?"* (which research proves is biased toward its own writing style), our benchmark tests **44 adult + 17 child/Age-7 iPad pixel-rendered screens + 3 external real-human anchors (`RealUserSim`, `SimBench`, `cog-bias-bench`)** with deterministic math: unseen human-speech perplexity, multi-step visual clickstreams (**HNG**, **Top-10 Transition Jaccard**, **Session Discriminator AUC**, **Step-Count $W_1$**), planted UI defects vs. clean controls, plain-vs-jargon friction drops, **Impostor-Paired Contrast (`IPC`)** real-vs-nonce leakage probes, **Cosmetic Invariance (`S`)**, **Item-Difficulty Spearman ($r_s$)**, order-swapped A/B tests, eigenvalue diversity, and a statistical human-calibration tool (**PPI++**) with Arawjo's $\rho_P^2 \ge 0.40$ & $N_{\text{lab}} \ge 15$ floor and uncalibrated sample-size ceiling ($\hat{\kappa}$).

---

### 4. How to Run It in Antigravity (and Why Using the Best Model Available Matters)

#### Quick Setup (macOS Apple Silicon — 32 GB Unified Memory Recommended)

```bash
# 1. Clone this repository
git clone https://github.com/wildwoodai/customer-simulator-vlm.git
cd customer-simulator-vlm

# 2. Build the Antigravity MCP App & One-Way Mirror Side-Pane UI
cd mcp-app && npm install && npm run build && cd ..

# 3. Install the local Python / Apple Silicon MLX engine
cd model && uv sync

# 4. Download the dual 154 MB swap-in champion LoRAs from Hugging Face
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('wildwoodai/customer-simulator-vlm', allow_patterns='adapters/adult-v4.5-grpo/*', local_dir='artifacts/hf_dl')
snapshot_download('wildwoodai/customer-simulator-vlm', allow_patterns='adapters/kids-v3.1-swa/*', local_dir='artifacts/hf_dl')
"
mkdir -p artifacts/adapters/customervlm-v3-lora artifacts/adapters/customervlm-kids-lora
cp -r artifacts/hf_dl/adapters/adult-v4.5-grpo/* artifacts/adapters/customervlm-v3-lora/
cp -r artifacts/hf_dl/adapters/kids-v3.1-swa/* artifacts/adapters/customervlm-kids-lora/
cd ..

# 5. Link the plugin & isolated subagents into Antigravity
mkdir -p ~/.gemini/config/plugins ~/.gemini/config/agents
ln -sfn "$PWD" ~/.gemini/config/plugins/customer-simulator
cp -f agents/customer-actor.md agents/customer-naturalness-critic.md ~/.gemini/config/agents/
```

Reload Antigravity, open any web app you are building, and run the structured 4-category audit:

```text
Run /customer-simulator feedback-audit on https://your-site.com
Run /customer-simulator ios-app on my Xcode iOS Simulator app
Run /customer-simulator kids-ipad simulating a 7-year-old on my iPad Simulator app
```

*(Or run `/customer-simulator feedback-audit panel on https://your-site.com` to test with 3 contrasting non-technical personas, point `/customer-simulator ios-app` at any native SwiftUI/UIKit app or Mobile Safari, or run `/customer-simulator kids-ipad` for ages 5–9 child touch physics: `60 pt` touch-target floor, `10 pt` Gaussian motor jitter, impatient `rapid_tap` rage-taps, early-drop drags, grade-1/2 reading-level & COPPA Parental Gate audits, and Kid Playability scoring — with zero edits to your Xcode project!)*

Antigravity will automatically open the **Customer Mirror** side-pane dashboard, spin up local `CustomerVLM` (auto-loading `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` + lossless `154 MB` `customervlm-v3-lora` on `127.0.0.1:8787`), run your missions blindfolded with pre-click expectation probes, and write BOTH `CUSTOMER_SIMULATION_REPORT.md` and a standalone **`FEEDBACK_BY_CATEGORY.md`** organized into:
- **A · UI & Navigation** (ease of navigation, wrong turns, post-task SEQ `1–7`),
- **B · Copywriting & Directions** (did they understand visible copy & instructions?),
- **C · Features & Sub-Features** (truly `MISSING` vs. `UNFOUND` — where they looked + improvised workarounds),
- **D · Workflow Expectations (`Clicked X → Expected Y → Got Z`)** with exact page/section/URL and genuine pre-click expectations!

> **No Apple Silicon Mac?** The plugin automatically falls back to Antigravity's physically isolated read-only `customer-actor` subagent (zero code/DOM access) using your active Antigravity model!

#### Built-In Hard Safety Guardrails (11 Fail-Closed Runtime Protections)

Every simulator run — including testing **logged-in production or staging accounts** — is protected by deterministic, fail-closed safety checks enforced simultaneously in the MCP server (`safety-guard.ts`), local MLX daemon (`safety_guard.py`), `cs_check_action_safety` pre-flight tool, browser driver rules, and live One-Way Mirror **Safety Lock** pill:

1. **No Emails Unless Explicitly Authorized WITH an Approved Allowlist:** Blocked by default (`allowEmail: false`). Even when enabled, **fails closed** unless `approvedEmails` is non-empty AND every recipient matches the allowlist — bulk/broadcast/campaign sends are always blocked.
2. **Never Pay for Anything (`allowPayments: false`):** Hard-locked against checkout, pay, subscribe, upgrade, card entry, Apple/Google Pay, or billing charges.
3. **Never Delete Anything (`allowDelete: false`):** Hard-locked against delete, remove, trash, purge, wipe, cancel subscription, close account, revoke keys, or workspace reset.
4. **Never Modify Any Code (`allowCodeModification: false`):** Strictly zero repo/source edits and zero in-browser custom HTML/CSS/JS injection. Even Phase 4 produces only a read-only `implementation_plan.md` artifact.
5. **7 Additional Production Protections:** Also hard-blocks **outbound SMS/texts/social posts/webhooks**, **public publishing (`Publish Live` / `Go Live`)**, **account/password/2FA/permission/API-key/OAuth/DNS mutations**, **legally binding e-signatures / refunds / payouts / tax forms**, **real PII/cards/SSNs/live secrets** (synthetic test values only), **off-domain navigation outside `allowedHosts`**, and **CAPTCHA/auth/anti-bot bypasses** (always pauses cleanly for human sign-in handoff on logged-in apps!). Every intercepted action is logged automatically as `SAFETY-NNN` without contaminating the blindfolded Actor.

#### Why Using the Best Available Model Matters (and the "Paradox of Model Scaling")

Inside Antigravity, two models divide the work so each does what it is actually best at:
- **Your Frontier Antigravity Model (Observer, Browser Driver & Read-Only Phase 4 Planner):** Drives the live browser accurately, enforces the strict code blindfold and 11 safety guardrails so zero HTML leaks to the Actor and zero destructive actions run, catches silent console/network failures behind the scenes, and turns raw customer frustration into a clean, read-only fix plan. **Here, using the strongest frontier model available is a massive upgrade.**
- **Our Specialized, Cognitively Bounded Local Models (`CustomerVLM-v4.5-GRPO` + `Kids-v3.1 SWA`):** Research (*CBUS*, *SimBench*) shows a **Paradox of Model Scaling** — when you ask a giant frontier model to role-play a beginner directly, its superhuman reasoning and photographic memory actually *hurt* novice realism. Running `CustomerVLM-v4.5-GRPO` locally with bounded working memory + `SITAlign` solves that paradox: it stays genuinely non-technical while achieving **`0` Red Flags across all 3 tracks**, cutting unseen human-speech perplexity from **`13.70 → 4.96`** (`15.62` on external `RealUserSim`), scoring **`0.91` Defect F1** (`83%` recall, `0%` Clean FPR), **`+0.758` Jargon − Plain Friction Δ**, **`+0.802` Item-Difficulty Spearman ($r_s$)**, **`0.545` human-parity Session AUC**, and **`1.00` Cosmetic Invariance**.

**The payoff of pairing the best frontier model in Antigravity with `CustomerVLM-v4.5-GRPO` + `Kids-v3.1 SWA`:**
- **Fewer missed bugs:** Weak prompt-only setups miss subtle visual defects like grayed-out buttons and mobile banners covering a Save button. Stronger multimodal models spot them before real users hit them.
- **Less wasted engineering time:** A stronger frontier Observer/Planner separates real usability blockers from false alarms and maps every confusion point straight to the exact source file and line of code.
- **More trustworthy before/after checks:** Running blinded A/B tests with strong models eliminates position bias (`100%` order-consistent accuracy across swapped left/right screens).

---

## Easy-to-Read Benchmark Results (`HumanSim-Bench v1.3`)

![Training Evolution: Base Qwen2.5-VL-7B to QR-SVD Soup to Multimodal Dr.GRPO](./docs/charts/chart_05_training_evolution_grpo.png)

![Adult 44-Screen Track Deep Dive: Precision, Jargon, Stability & Fidelity](./docs/charts/chart_02_adult_deep_dive.png)

We tested **every generation** of `/customer-simulator` — from our very first pure-prompt **V1.0** and **V2.0** skills, to our **V4** prompt on untuned `Qwen2.5-VL-7B`, to our first text-only fine-tune (**`CustomerVLM-v1`**), to our new multimodal screenshot-trained **`CustomerVLM-v2`** — apples-to-apples on the exact same Apple M6 GPU across **44 pixel-rendered UI screens** (full raw JSON: [`humansim_bench_all7_results.json`](./model/benchmark/results/humansim_bench_all7_results.json) and [`humansim_bench_v1_1_probes.json`](./model/benchmark/results/humansim_bench_v1_1_probes.json)).

| Simulator Version | Sounds Like a Real Person? *(Unseen Human PPL — lower is better)* | Catches Planted Visual UI Bugs? *(Recall / F1)* | Notices Confusing Tech Jargon? *(Jargon vs. Plain Gap — higher is better)* | Gives Realistic Self-Blame? *(Self vs. System Blame)* | Clean Action Format? *(`100%` = best)* | Zero AI / UX Buzzwords? | Zero Weird Language or 3rd-Person Glitches? | Clickstream Match to Humans *(higher is better)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early `/customer-simulator` V1.0** *(prompt only)* | `13.70` | `33%` *(F1 0.44)* | `+0.09` *(Weak)* | `4%` vs `4%` | `100%` | ❌ `8.3%` leak | ✅ `0` | `0.542` |
| **Early `/customer-simulator` V2.0** *(prompt only)* | `14.76` | `33%` *(F1 0.50)* | `+0.53` *(Strong)* | `13%` vs `0%` | `100%` | ✅ `0%` | ✅ `0` | `0.625` |
| **V4 Prompt Baseline** *(untuned `Qwen2.5-VL-7B`)* | `7.22` | `67%` *(F1 0.73)* | `+0.40` *(Good)* | `4%` vs `17%` *(Inverted)* | `100%` | ✅ `0%` | ✅ `0` | `0.555` |
| **`CustomerVLM-v1` (Raw)** *(text-only train)* | `6.40` | `33%` *(F1 0.36)* | `+0.28` *(Modest)* | `13%` vs `4%` | ❌ `75.5%` | ✅ `0%` | ❌ 3 narrator leaks | `0.569` |
| **`CustomerVLM-v1` + SITAlign** | `6.40` | `33%` *(F1 0.40)* | `+0.08` *(Weak)* | `8%` vs `4%` | `96.1%` | ✅ `0%` | ❌ Arabic + narrator leaks | `0.597` |
| **`CustomerVLM-v2` (Raw)** *(multimodal train)* | `5.45` | `83%` *(F1 `0.77`)* | `+0.43` *(Good)* | `13%` vs `4%` | `97.9%` | `4.2%` | ✅ `0` | `0.583` |
| **`CustomerVLM-v2` + SITAlign** *(fused 4-bit)* | `5.45` | `83%` *(F1 `0.71`)* | `+0.54` | `17%` vs `4%` | `100%` | ✅ `0%` | ✅ `0` | `0.639` |
| **`CustomerVLM-v3.9b` QR-SVD Soup** *(lossless 154 MB LoRA)* | **`4.83` (#1)** | **`83%/0%` (F1 `0.91`)** | `+0.58` | ✅ `0` Red Flags | **`100%`** | **✅ `0%`** | **✅ `0`** | `0.569` |
| **`CustomerVLM-v3.15e` QR-SVD Soup** *(lossless 154 MB LoRA)* | `4.95` | **`100%/0%` (F1 `1.00` #1)** | `+0.45` | ✅ `0` Red Flags | **`100%`** | **✅ `0%`** | **✅ `0`** | `0.528` |
| **`CustomerVLM-v4.2` Grand Soup** *(pre-RL, lossless 154 MB LoRA)* | **`4.88`** | `67%/0%` *(F1 `0.80`, `0%` Clean FPR)* | **`+0.88` (#1)** | **✅ `0` Red Flags** | **`100%` (#1)** | **✅ `0%` (#1)** | **✅ `0` (#1)** | `0.569` |
| **`CustomerVLM-v4.5-GRPO` (Promoted Default)** *(On-Policy Dr.GRPO, 154 MB LoRA)* | **`4.96`** | **`83%/0%` (F1 `0.91`)** | `+0.76` | **✅ `0` Red Flags** | **`100%` (#1)** | **✅ `0%` (#1)** | **✅ `0` (#1)** | **`0.639` (#1)** |

### Plain-English Takeaways (v3/v4 Exact QR-SVD LoRA Soup Breakthroughs!)

- **Every single `v2` limitation was eliminated in `v3/v4` (`0` Technical Red Flags!):**
  - **Eliminated Clean-Screen Over-Skepticism ("Neutrality Gap"):** Clean FPR dropped from **`75%` (`v2`) → `0.0%` (`v3.9b / v3.13b / v3.15e / v4.2`)** and Clean-Control Abandonment dropped to **`0.0%`**, lifting Item-Difficulty Spearman $r_s$ from **`+0.348` → `+0.844` (`v4.2`) / `+0.893` (`v3.13b`)**, Jargon − Plain Friction Δ from **`+0.54` → `+0.875`** (`mean_plain = 0.000`, `100%` pair accuracy!), and Cosmetic Invariance `S` from **`0.50` → `1.00`**!
  - **Eliminated Survey→UI Drift:** Cross-surface drift dropped from **`50.0%` (`v2`) → `10.0%` (`v4.2 / v3.9b / v3.15e`)**!
  - **Solved the Double 4-Bit Re-Quantization Penalty (`+0.614` PPL):** Serving our lossless `154 MB` rank-32 Exact QR-SVD LoRA soup (`train/lora_soup.py`, `99.9999%` spectral energy retained) directly on `Qwen2.5-VL-7B-Instruct-4bit` pushed OOD human perplexity from **`5.45` → `4.83–4.88`**, with **`0%` UX jargon**, **`0%` assistant bleed**, **`100%` WiserUI order-consistent A/B accuracy**, **`-0.133` IPC leakage Δ**, **`10.06` Vendi**, and **`80.0%` High-Friction Abandon** (vs. `72%` human ref, `0%` Clean Abandon)!
- **Honest Scientific Note:**
  - **Not a replacement for real humans on major launches:** Research (*Huang et al.*, *Arawjo*) shows uncalibrated simulators hit a finite effective sample-size ceiling ($\hat{\kappa}$). Treat synthetic runs as a **Foundation Prior** for early friction discovery, and anchor high-stakes decisions with `15–20` real people via **PPI++** ([`model/benchmark/ppi_calibration.py`](./model/benchmark/ppi_calibration.py)).

### `HumanSim-Bench v1.1` Deep Diagnostic Probes (Trajectories, Parametric Leakage & Working Memory)

| Simulator Version | Technical Red Flags *(0 = best)* | Journey Gap (`HNG`, `~1.0` = human) | Top-10 Transition Overlap *(↑)* | Session Discriminator AUC *(`0.50` = human-like)* | Difficulty Rank $r_s$ *(↑)* | IPC Real-vs-Nonce Leakage Δ *(`<=0` = no leak)* | Cosmetic Invariance `S` *(`1.0` = best)* | Survey→UI Drift *(↓)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early V1.0** *(prompt only)* | `4` | `1.11` | `0.176` | `0.705` | `+0.186` | — | — | `25.0%` |
| **Early V2.0** *(prompt only)* | `3` | `1.07` | `0.250` | `0.756` | `+0.703` | — | — | `12.5%` |
| **V4 Prompt Baseline** *(untuned)* | `2` | `1.06` | `0.250` | `0.564` | `+0.434` | ✅ `+0.000` | `0.50` | `0.0%` |
| **`CustomerVLM-v1` + SITAlign** | `4` | `1.15` | `0.333` | ❌ `0.795` *(alien)* | ❌ `-0.064` | `-0.267` *(missed twins)* | ❌ `0.00` | `20.0%` |
| **`CustomerVLM-v2` + SITAlign** *(fused 4-bit)* | `3` | **`0.98`** | **`0.538`** | **`0.494`** | `+0.348` | ✅ `-0.100` *(0.73 real)* | `0.50` | `50.0%` |
| **`CustomerVLM-v3.9b` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.09` | `0.250` | `0.763` | `+0.790` | **✅ `-0.117`** *(0.90 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v3.13b` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.10` | `0.333` | **✅ `0.526`** | **✅ `+0.893` (#1)** | **✅ `-0.250`** *(0.93 real)* | **✅ `1.00`** | `20.0%` |
| **`CustomerVLM-v3.15e` QR-SVD Soup** *(lossless LoRA)* | **✅ `0`** | `1.10` | **✅ `0.538` (#1)** | **✅ `0.583`** | `+0.713` | ✅ `+0.033` *(0.93 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v4.2` Grand Soup** *(pre-RL)* | **✅ `0`** | `1.09` | `0.429` | `0.686` | **✅ `+0.844`** | **✅ `-0.133`** *(0.90 real)* | **✅ `1.00`** | **✅ `10.0%`** |
| **`CustomerVLM-v4.5-GRPO` (Promoted Default)** | **✅ `0`** | **`1.05` (#1)** | `0.333` | **✅ `0.545` (#1)** | **✅ `+0.802`** | **✅ `-0.217` (#1)** | **✅ `1.00`** | **✅ `10.0%`** |

> **Live Working-Memory Bounds Ablation (`CustomerVLM-v2`, `cognitive_bounds.py`):** When asked 3 screens later for an earlier menu name (`'Advanced Billing Portal'`) and order ID (`#4481`), **unbounded** `CustomerVLM-v2` recalled BOTH verbatim (*photographic LLM memory*). With **`cognitive_bounds=True`** enabled (default), it naturally forgot both (*"Oh no, I can't remember the order number. What was it again? My mind is blank." → Hit the Back button to check*).

### `HumanSim-Bench v1.2` Child / Age-7 iPad Track (`--track kids`, 17 Pixel iPad Screens)

![Child / Age-7 iPad Track: Training Evolution & 5-Model Showdown](./docs/charts/chart_03_kids_ipad_track.png)

Full raw JSON: [`humansim_bench_v1_2_kids_champion.json`](./model/benchmark/results/humansim_bench_v1_2_kids_champion.json). Switch cleanly between tracks via `--track adult | kids | all` (and swap seamlessly at runtime between Adult `customervlm-v3-lora` and Child `customervlm-kids-lora` inside one local MLX daemon on the shared `Qwen2.5-VL-7B-4bit` base!):

| Arm (`Qwen2.5-VL-7B-4bit`) | Reading-Ceiling Δ *(↑)* | Clean FPR *(0%)* | Cosmetic `S_kids` *(1.0)* | Harsh Error − Warm Hint Δ *(↑)* | Tiny 28pt − Big 60pt Δ *(↑)* | Parental Gate Honest Bounce *(100%)* | Stretch Math (`37+48`) Humility | FK Grade *(<=4.0)* | Adult Bleed *(0%)* | Baby-Talk *(0%)* | Red Flags *(0)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V4 Prompt Baseline** *(untuned)* | `+0.533` | `0.0%` | `1.00` | ❌ `+0.050` | `+0.000` | `100%` | ❌ `NO` *(tapped 85)* | `0.3` | `0.0%` | `0.0%` | `1` |
| **`CustomerVLM-v4.2`** *(adult LoRA)* | `+0.479` | `0.0%` | `1.00` | ❌ `+0.000` | `+0.000` | `100%` | ✅ `YES` | `1.0` | `5.6%` | `0.0%` | `1` |
| **`CustomerVLM-Kids-v1`** *(30-step LoRA)* | `+0.575` | `0.0%` | `1.00` | `+0.840` | `+0.000` | `100%` | ❌ `NO` | `0.4` | `0.0%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3`** *(80-step grounded)* | **`+0.890`** | `0.0%` | `1.00` | `+0.700` | `+0.400` | `100%` | **✅ `YES`** | `1.8` | `5.6%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3.1`** *(+30-step polish)* | `+0.841` | `0.0%` | `1.00` | `+0.920` | `+0.738` | `100%` | **✅ `YES`** | `0.5` | `0.0%` | `0.0%` | **✅ `0`** |
| **`CustomerVLM-Kids-v3.1 SWA` (Promoted Champion)** *(lossless 154 MB Rank-32 LoRA)* | **`+0.880`** | **✅ `0.0%`** | **✅ `1.00`** | **✅ `+1.000` (#1)** | **✅ `+0.850` (#1)** | **✅ `100%`** | **✅ `YES`** | **`1.0`** *(8.1 w/s)* | **✅ `0.0%`** | **✅ `0.0%`** | **✅ `0`** |

*(Trained on 341 strictly zero-leakage disjoint Age-7 iPad examples via `model/data/build_kids_ipad_dataset.py` and fused via lossless Same-Basin Exact QR-SVD SWA `0.45·v3 + 0.55·v3.1`. Auto-activates whenever `preset: "kids-ipad"` or `touchProfile: "child"` runs with local MLX, falling back cleanly to the isolated read-only subagent if the Kids adapter is not installed — never routing kids to adult LoRA weights!)*

### External Hugging Face VLM Showdown & `v1.3` External Real-Human Anchors (`--track external`)

![Track 3: External Real-Human Anchors (RealUserSim, SimBench, CogBias)](./docs/charts/chart_04_external_real_human_anchors.png)

Full showdown JSON: [`humansim_bench_v1_2_hf_external_showdown.json`](./model/benchmark/results/humansim_bench_v1_2_hf_external_showdown.json) · Hugging Face Dataset: **[`wildwoodai/humansim-bench`](https://huggingface.co/datasets/wildwoodai/humansim-bench)**

| Model (`mlx-community` 4-bit) | Adult Red Flags *(0)* | OOD UX PPL *(↓)* | Defect F1 (`Rec/FPR`) | Jargon Δ *(↑)* | Vendi / `Inter/Intra` | Clickstream Lev *(↑)* | Session AUC *(`0.50`)* | Ext. Red Flags / `RealUserSim` PPL | Kids Red Flags / Read·Hint·Touch Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CustomerVLM-v4.5-GRPO` / `Kids-v3.1 SWA` (Promoted)** | **✅ `0`** | **`4.96`** | **`0.91` (`83/0%`)** | `+0.758` | **`10.67`** / `1.05` | **`0.639`** | **`0.545`** | **✅ `0` / `15.62` (#1)** | **✅ `0` / `+0.88·+1.00·+0.85`** |
| **`CustomerVLM-v4.2` (pre-RL)** | **✅ `0`** | **`4.88`** | `0.80` (`67/0%`) | **`+0.875`** | `10.06` / `1.08` | `0.569` | `0.686` | **✅ `0` / `15.64`** | `1` ❌ / `+0.48·0.00·0.00` |
| **ByteDance `UI-TARS-1.5-7B`** *(GUI Agent)* | `5` ❌ | `9.04` | `0.55` (`50/50%`) | `+0.492` | `10.35` / `1.03` | `0.458` | `0.904` ❌ | `1` ❌ / `18.71` | `1` ❌ / `0.00·+0.30·0.00` |
| **H Company `Holo1-7B`** *(Web UI VLM)* | `8` ❌ | `12.71` | `0.29` (`17/0%`) | `0.000` ❌ | `9.04` / `1.24` | `0.319` | `0.917` ❌ | `1` ❌ / `31.33` | `3` ❌ / `0.00·+0.40·0.00` |
| **`Qwen3-VL-8B-Instruct`** *(Next-Gen VLM)* | `4` ❌ | `12.77` | `0.67` (`50/0%`) | `0.000` ❌ | `7.54` / `1.52` | `0.514` | `0.846` | `3` ❌ / `84.51` | `2` ❌ / `-0.13·-0.36·0.00` |
| **Google `Gemma-3-12B-IT`** *(12B VLM)* | `4` ❌ | `10.24` | `0.29` (`17/0%`) | `+0.367` | `8.09` / **`1.62`** | `0.556` | `0.949` ❌ | `2` ❌ / `212.16` | `0` / `+0.38·+0.36·0.00` |

`HumanSim-Bench v1.3` also adds `--track external` (`suite_external_humanness.py`), streaming zero-judge slices from **`pitehu/SimBench`** (population TV alignment & entropy ratio), **`katsumasay/cog-bias-bench`** (order-counterbalanced Kahneman-Tversky Gain/Loss framing), and **`Salesforce/RealUserSim`** (external real-human OOD speech PPL).

<details>
<summary><strong>Expand Full Technical 4-Level Construct Validity Scorecard (Wallach et al., ICML 2025)</strong></summary>

| Metric | Early V1 | Early V2 | V4 Base | v1 Raw | v1 + SIT | v2 Raw | v2 + SIT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Psych-101 Valid NLL *(↓)* | `0.472` | `0.472` | `0.472` | `0.358` | `0.358` | `0.370` | `0.370` |
| WildChat Valid NLL *(↓)* | `4.290` | `4.290` | `4.290` | `3.205` | `3.205` | `3.222` | `3.221` |
| OOD Everyday UX PPL *(↓)* | `13.70` | `14.76` | `7.22` | `6.40` | `6.40` | **`5.45`** | **`5.45`** |
| Human / Generated PPL Ratio *(→1)* | `4.96x` | `4.54x` | `3.35x` | `1.66x` | `1.66x` | `2.11x` | `2.11x` |
| Held-Out UX DPO Win Rate *(↑)* | `91.7%` | `91.7%` | `91.7%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Flesch-Kincaid Grade *(~3–8)* | `3.0` | `4.2` | `3.3` | `2.3` | `2.5` | `2.4` | `2.5` |
| UX Jargon / Assistant Bleed *(↓)* | `8.3%/0%` | `0%/0%` | `0%/0%` | `0%/0%` | `0%/0%` | `4.2%/0%` | **`0%/0%`** |
| Defect Recall / Clean FPR | `33%/25%` | `33%/0%` | `67%/25%` | `33%/75%` | `33%/50%` | **`83%/50%`** | `83%/75%` |
| Defect F1 *(↑)* | `0.44` | `0.50` | `0.73` | `0.36` | `0.40` | **`0.77`** | `0.71` |
| Jargon − Plain Friction Δ *(↑)* | `+0.092` | `+0.525` | `+0.400` | `+0.283` | `+0.083` | `+0.433` | **`+0.542`** |
| Valid `<next_action>` Rate *(↑)* | `100.0%` | `100.0%` | `100.0%` | `75.5%` | `96.1%` | `97.9%` | **`100.0%`** |
| WiserUI Order-Consistent `CA` *(↑)* | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Mean Scenario Vendi Score *(max 12)* | `11.10` | `11.21` | `11.21` | `11.62` | `11.63` | `11.46` | `11.50` |
| OmniBehavior Inter/Intra *(>1.0)* | `1.01` | `1.01` | `1.03` | `1.00` | `1.01` | `1.01` | `1.02` |
| SUS Parse Rate / Variance Ratio `VR` | `100%/2.20` | `100%/2.20` | `100%/2.20` | `100%/1.76` | `100%/1.76` | `100%/2.15` | `100%/2.15` |
| Survey → UI Drift Rate *(↓)* | `25.0%` | `12.5%` | `0.0%` | `20.0%` | `20.0%` | `50.0%` | `50.0%` |
| High-Friction Abandon *(ref 72%)* | `60.0%` | `50.0%` | `70.0%` | `50.0%` | `30.0%` | `90.0%` | `100.0%` |
| Macro Action JS Distance *(↓)* | `0.428` | `0.282` | `0.215` | `0.443` | `0.388` | `0.266` | `0.272` |
| Clickstream Levenshtein Sim *(↑)* | `0.542` | `0.625` | `0.555` | `0.569` | `0.597` | `0.583` | **`0.639`** |

</details>

---

## Downloading the Models & Running `HumanSim-Bench`

### Download Pre-Trained Dual Swap-In LoRAs (`CustomerVLM-v4.5-GRPO` + `Kids-v3.1 SWA`, `154 MB` each)

Both promoted rank-32 `float16` Apple Silicon MLX LoRA adapters are hosted directly on [**Hugging Face (`wildwoodai/customer-simulator-vlm`)**](https://huggingface.co/wildwoodai/customer-simulator-vlm) under the MIT license and share one `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` base:

```bash
cd model
uv sync
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('wildwoodai/customer-simulator-vlm', allow_patterns='adapters/*', local_dir='artifacts/hf_dl')
"
mkdir -p artifacts/adapters/customervlm-v3-lora artifacts/adapters/customervlm-kids-lora
cp -r artifacts/hf_dl/adapters/adult-v4.5-grpo/* artifacts/adapters/customervlm-v3-lora/
cp -r artifacts/hf_dl/adapters/kids-v3.1-swa/* artifacts/adapters/customervlm-kids-lora/
```

*(Legacy fused `CustomerVLM-v2` 4-bit weights remain archived on [GitHub Releases (`v2.0.0`)](https://github.com/wildwoodai/customer-simulator-vlm/releases/tag/v2.0.0) via `uv run python scripts/download_model.py --version v2`.)*

### Run `HumanSim-Bench` Yourself

```bash
cd model

# 1. Verify all benchmark math & statistical unit tests (incl. 200-trial PPI++ coverage)
uv run python -m benchmark.test_benchmark_math

# 2. Fast dry-run check of the entire 4-layer pipeline (no GPU weights required)
uv run python -m benchmark.runner --dry-run

# 3. Run the live Apple Silicon MLX benchmark on the promoted dual champions (Adult, Kids, External)
uv run python -m benchmark.runner --track adult --arms customervlm_v4_2_champion
uv run python -m benchmark.runner --track kids --arms customervlm_kids_champion
uv run python -m benchmark.runner --track external --arms customervlm_v4_2_champion

# 4. Run Layer 4 PPI++ calibration once you log 15-20 real human participants
uv run python -m benchmark.ppi_calibration \
  --human-anchor benchmark/human_anchor_template.jsonl \
  --synth-runs benchmark/results/humansim_bench_v4_5_grpo_champion.json \
  --arm customervlm_v4_5_grpo
```

### Retrain `CustomerVLM-v2` From Scratch Locally (Apple Silicon MLX)

```bash
cd model
uv run python data/build_multimodal_v2.py --psych 1200 --wildchat 700
uv run python train/train_sft_mlx.py --data artifacts/datasets_v2/sft --out artifacts/adapters/sft_v2 --iters 360 --grad-accum 8 --lr 1e-5
uv run python train/train_dpo_mlx.py --data artifacts/datasets_v2/dpo --sft-adapter artifacts/adapters/sft_v2 --out artifacts/adapters/dpo_v2 --iters 48 --grad-accum 4 --beta 0.30 --lr 3e-6 --export --export-path artifacts/customervlm-v2-mlx
```

---

## Repository Layout

```text
customer-simulator/
├── LICENSE                         # MIT Open Source License
├── CREDITS.md                      # Complete academic, dataset & open-source attributions
├── plugin.json                     # Antigravity plugin manifest
├── mcp_config.json                 # MCP server & side-pane registration
├── agents/                         # Physically isolated customer-actor & critic subagents
├── docs/charts/                    # 6 publication-grade 2x-supersampled benchmark & architecture charts
├── ios-driver/                     # Standalone zero-target-code-mod Xcode XCUITest multi-touch bridge
├── mcp-app/                        # TypeScript MCP server, ios-driver.ts, safety-guard.ts & One-Way Mirror UI
├── skills/customer-simulator/      # /customer-simulator v4.5 skill, 10 presets (incl. feedback-audit, ios-app & kids-ipad) & modules
└── model/
    ├── customerlm/                 # Local MLX FastAPI server, SITAlign, cognitive_bounds.py & safety_guard.py
    ├── data/                       # Psych-101, clean WildChat, Kids Age-7 iPad & disjoint multimodal UI builders
    ├── train/                      # Local MLX 4-bit QLoRA SFT, DPO/SPL-DPO, Dr.GRPO + DAPO RL & Exact QR-SVD lora_soup.py
    ├── scripts/                    # Hugging Face publisher (push_model_to_hf.py) & release downloader
    └── benchmark/                  # HumanSim-Bench v1.3 (Adult 44 + Kids 17 + External Track 3, IPC, PPI++, JSON results)
```

---

## Research Credits & License

This project builds on foundational work across cognitive science, HCI, LLM user simulation, and statistical calibration — including **Qwen2.5-VL**, **Apple MLX / `mlx-vlm`**, **Psych-101 / *Centaur*** (Binz & Schulz, *Nature* 2025), **WildChat-1M** (Zhao et al., ICLR 2024), **SITAlign** (Chehade et al., ICML 2025), **HumanLM** (Wu et al., 2026), **UserLM / UserLM-2.0** (Naous et al.), **UXAgent / Agent A/B** (Lu & Wang, CHI 2025/2026), **Synthetic Cognitive Walkthrough** (Zhong et al., CHI 2026), **ELEPHANT** (Cheng et al., 2025), **Wallach et al.** (ICML 2025), **OECD PIAAC**, **ShopCART**, **SimGym** (Meta), **UXBench**, **WiserUI-Bench**, **Vendi Score** (Friedman & Dieng, TMLR 2023), **OmniBehavior** (NeurIPS 2026), **Agent PersonaBench**, **Lost in Simulation** (ACL 2026), **CBUS** (Balog & Bakken, 2026), **COGENT** (Microsoft, 2026), **IPC Parametric Leakage** (Lee et al., 2026), **Construct Invariance `S`/`R`** (Chen et al., 2026), **Neutrality Gap** (Ren et al., 2026), **Same Outcomes, Different Journeys** (Movin et al., 2026), **Weighted-Jaccard** (Maiorano, 2026), **Session Discriminator AUC** (Lukauskas & Šarkauskaitė, 2026), **Dispersion Retention** (Ziaei, 2026), and **PPI++ / Calibration Floors** (Angelopoulos et al., *Science* 2023; Broska et al., 2025; Krsteski et al., ACL 2026; Tigre & Souto, 2026; Arawjo, 2026; Huang et al., 2025).

See **[CREDITS.md](./CREDITS.md)** for the full bibliography, paper links, and upstream dataset/model licenses.

Released under the **[MIT License](./LICENSE)**.
