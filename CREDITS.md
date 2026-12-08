# Research Credits, Datasets & Open-Source Attribution

This repository (**Customer Simulator Antigravity Plugin**, **CustomerVLM**, and **HumanSim-Bench**) stands on the shoulders of extraordinary HCI, cognitive science, machine learning, and statistical measurement researchers. All code, benchmark harnesses, UI fixtures, and plugin assets in this repository are released under the **MIT License** (`LICENSE`). Upstream models and training datasets retain their original permissive licenses noted below.

---

## 1. Base Models, Runtime & Training Datasets (Powering `CustomerVLM`)

| Resource | Authors / Maintainers | License | How We Use It |
|---|---|---|---|
| **Qwen2.5-VL-7B-Instruct** & **`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`** | Qwen Team (Alibaba Cloud) & MLX Community | Apache 2.0 | Vision-language backbone fine-tuned locally on Apple Silicon into `CustomerVLM-v1` and `CustomerVLM-v2`. |
| **Apple MLX, `mlx-lm`, and `mlx-vlm`** | Apple Machine Learning Research & Blaizzy (`mlx-vlm`) | MIT | Local 4-bit QLoRA SFT, Multimodal DPO, weight fusion/quantization, and Metal GPU inference on macOS Apple Silicon. |
| **Psych-101** (`marcelbinz/Psych-101`) | Marcel Binz, Eric Schulz et al. (*Centaur*, *Nature* 2025) | Apache 2.0 | Trial-by-trial empirical human behavioral & psychological choices grounding risk aversion, bounded rationality, and human choice distributions. |
| **WildChat-1M** (`allenai/WildChat-1M`) | Wenting Zhao et al. (AllenAI, ICLR 2024) | ODC-By | Strictly filtered English non-code, non-fiction everyday human utterances (turn-flipped per `UserLM`) grounding casual spoken cadence. |

---

## 2. Research Foundations for the Simulator & `CustomerVLM` Architecture

- **Marcel Binz & Eric Schulz** (*Helmholtz Munich / Max Planck Institute*) — *Centaur: A Foundation Model of Human Cognition* (*Nature*, 2025); *Using Cognitive Psychology to Understand GPT-3* (*PNAS*, 2023). Inspired likelihood-based human cognition modeling and `Psych-101` SFT.
- **Tarek Naous, Philippe Laban, Mustafa Omer Gul, Tanya Goyal, Wei Xu & Jennifer Neville** (*Microsoft Research, Georgia Tech*) — *Flipping the Dialogue: Training and Evaluating User Language Models (`UserLM-8b`)* (arXiv:2510.06552) and *`UserLM-2.0`: Towards User Simulators That Stay on Task and Still Sound Natural* (arXiv:2610.31512). Diagnosed "Assistant Bias" and inspired our turn-flipped human corpus and adversarial naturalness critic.
- **Shirley Wu, Diyi Yang, Jure Leskovec, James Zou, Evelyn Choi et al.** (*Stanford Univ., NYU*) — *HumanLM: Simulating Users with State Alignment Beats Response Imitation* (2026). Directly inspired our mandatory `<latent_state>`-first generation before `<think_aloud>` and `<next_action>`.
- **Mohamad Chehade, Soumya Suvra Ghosal, Souradip Chakraborty, Dinesh Manocha, Hao Zhu & Amrit Singh Bedi** (*UT Austin, UMD, UCF*) — *Bounded Rationality for LLMs: Satisficing Alignment at Inference-Time (`SITAlign`)* (ICML 2025). Directly powers our inference-time satisficing threshold decoder (`sit_align.py`).
- **Yuxuan Lu, Dakuo Wang, Bingsheng Yao & Toby Jia-Jun Li** (*Northeastern Univ., Amazon, Univ. of Notre Dame*) — *UXAgent* (CHI EA 2025, arXiv:2502.12561) & *Agent A/B* (CHI EA 2026, arXiv:2504.09723). Inspired dual-system perception/reflection loops, SUS scoring, and blinded A/B comparisons.
- **Ruican Zhong, David W. McDonald & Gary Hsieh** (*University of Washington*) — *Synthetic Cognitive Walkthrough: Aligning Large Language Model Performance with Human Cognitive Walkthrough* (arXiv:2512.03568 / CHI 2026). Proved DOM-reading LLMs act as super-users; directly motivated our strict pixel-only Actor blindfold.
- **Wei Xiang, Lingyun Sun, Hanfei Zhu, Suqi Lou et al.** (*Zhejiang University*) — *SimUser: Generating Usability Feedback by Simulating Various Users Interacting with Mobile Applications* (CHI 2024). Inspired our Actor/Observer separation and `390×844` mobile testing.
- **Joon Sung Park, Michael S. Bernstein, Percy Liang, Meredith Ringel Morris & Carrie Cai** (*Stanford Univ., Google DeepMind, UW, Northwestern*) — *Generative Agents* (UIST 2023) & *Generative Agent Simulations of 1,000 People* (2024). Inspired episodic persona memory and optional real-user grounding.
- **Myra Cheng, Esin Durmus, Dan Jurafsky, Diyi Yang et al.** (*Stanford Univ., Anthropic*) — *Marked Personas* (ACL 2023) & *ELEPHANT: Measuring and Understanding Social Sycophancy in LLMs* (2025). Inspired our ownership-blind third-party framing and anti-sycophancy audits.
- **Mrinank Sharma et al.** (*Anthropic, Oxford*) — *Towards Understanding Sycophancy in Language Models* (ICLR 2024, arXiv:2310.13548).
- **Angelina Wang, Jamie Morgenstern & John P. Dickerson** (*Stanford/Princeton, UW, UMD*) — *Large Language Models That Replace Human Participants Can Harmfully Misportray and Flatten Identity Groups* (*Nature Machine Intelligence*, 2025). Guided our shift from demographic caricatures to behavioral traits (`reading_depth`, `patience_budget`, `risk_aversion`).
- **Rafael Rafailov et al.** (*Stanford Univ.*) — *Direct Preference Optimization (DPO)* (NeurIPS 2023); **Tim Dettmers et al.** — *QLoRA* (NeurIPS 2023); **Kang et al.** (*UC Berkeley*, 2026) — *Assistant-Axis* token/voice diagnostics.
- **Lisa P. Argyle et al.** (*Political Analysis*, 2023), **John J. Horton et al.** (*Homo Silicus*, NBER 2023), **Gati Aher, Rosa I. Arriaga & Adam Tauman Kalai** (*Turing Experiments*, ICML 2023), **Tiancheng Hu & Nigel Collier** (*SimBench*, ACL 2024 / 2025), **Perttu Hämäläinen et al.** (CHI 2023), **Steve Krug** (*Don't Make Me Think!*), and **John Brooke** (System Usability Scale — SUS) & **Aaron Bangor et al.** (empirical human SUS norms).

---

## 3. Research Foundations for `HumanSim-Bench` (4-Layer Calibration Ladder)

- **Hanna Wallach, Meera Desai, A. Feder Cooper, Angelina Wang et al.** — *Position: Evaluating Generative AI Systems Is a Social Science Measurement Challenge* (ICML 2025, arXiv:2502.00561). Structures our 4-Level Construct Validity Scorecard (Conceptualization, Operationalization, Statistical Robustness, Ecological Validity).
- **OECD / NCES PIAAC (Survey of Adult Skills, Cycle 1 & Cycle 2, 2023/2024)** & **Nielsen Norman Group (NN/G)** (*Writing for Lower-Literacy Users*, *Computer Skill Levels*). Calibrates our target non-technical high-school adult cohort (narrow visual field, buried margin controls, plain-language vs. jargon sensitivity, search retries, and reluctance to admit reading difficulty).
- **Arjun Panickssery, Samuel R. Bowman & Shi Feng** — *LLM Evaluators Recognize and Favor Their Own Generations* (NeurIPS 2024). Directly motivates our strict **zero circular LLM-as-a-judge** architecture.
- **ShopCART** (2025/2026) & **Shop-R1** — Empirical macro-action shares (high search/abandonment, ~1.8% filter usage) and clickstream calibration.
- **SimGym** (Meta, arXiv:2602.01443) — Traffic-grounded browser agent evaluation, historical A/B direction alignment, and persona/memory ablation testing.
- **UXBench / uxWeb / Avenir-UX** (arXiv:2604.09581, arXiv:2604.26020) — Planted defect injection recall vs. clean-baseline false-positive rate and report-conditioned actionability.
- **WiserUI-Bench** — Order-Consistent Pairwise UI A/B Accuracy (`CA`) and position-bias flip diagnostics across swapped `(A, B)` / `(B, A)` pairs.
- **Dan Friedman & Adji Bousso Dieng** — *The Vendi Score: A Diversity Evaluation Metric for Machine Learning* (TMLR 2023). Exact eigenvalue semantic diversity kernel detecting mode collapse.
- **OmniBehavior** (NeurIPS 2026) — Inter-User vs. Intra-User behavioral distance ratio diagnosing population homogenization.
- **Agent PersonaBench** — Cross-surface adherence audit contrasting static text survey answers against live visual UI behavior.
- **Lost in Simulation** (ACL 2026, `2026.acl-long.2192`) — Human–LLM Expected Calibration Error (`ECE`) and human self-blame vs. LLM system-blame attribution inversion.
- **Anastasios N. Angelopoulos, Stephen Bates, Clara Fannjiang, Michael I. Jordan & Tijana Zrnic** — *Prediction-Powered Inference (`PPI` / `PPI++`)* (*Science*, 2023). Powers Layer 4 mathematically valid debiasing and confidence intervals.
- **David Broska, Michael Howes & Austin van Loon** (*Sociological Methods & Research*, 2025), **Krsteski et al.** (*Valid Survey Simulations with Limited Human Data*, ACL 2026, arXiv:2510.11408), and **Tigre & Souto** (*When Can You Trust Your Synthetic Users?*, arXiv:2609.13148). Govern our 60–80% held-out human rectification budget split, Effective Sample Size (`ESS`), MNAR dropout checks, and `TRUST_WITH_PPI++` / `CORRECT_VIA_PPI++` / `WALK_AWAY` operational gates.
- **Wave 1–5 Research Incorporated in `HumanSim-Bench v1.1` & `CustomerVLM` Cognitive Bounds:**
  - **Lee et al.** (*Impostor-Paired Contrast (`IPC`) / Parametric Knowledge Leakage*, arXiv:2610.39939): Measures whether simulated novices leak memorized real-world jargon (`Webhook`, `JSON`, `2FA TOTP`) compared to morphologically matched fabricated nonce twins (`Webhusk`, `JRON`, `2FA TOPT`).
  - **Krisztian Balog & Nolwenn Bakken** (*Cognitively-Bounded User Simulators (`CBUS`)*, arXiv:2608.30033) & **Tiancheng Hu & Paul Röttger** (*SimBench*, arXiv:2510.17516): Documented the **Paradox of Model Scaling** (stronger frontier models & CoT degrade novice fidelity), item-difficulty Spearman rank correlation ($r_s$), and finite working-memory bounds.
  - **Microsoft Research (`COGENT`)** (arXiv:2611.31559) & **Ruican Zhong et al.** (*Simulating Human-like Exploratory Behavior*, CHI 2026): Inspired our **Human-Normalized Gap (`HNG`)**, decaying working-memory proposition buffer, and narrow peripheral visual field (`cognitive_bounds.py`).
  - **Chen et al.** (*Construct-Preserving Invariance `S` vs. Construct Sensitivity `R`*, arXiv:2608.24419) & **Ren et al.** (*Neutrality Gap & Caricatured Incompetence*, arXiv:2609.35036; **Gupta et al.**, 2023): Govern our cosmetic invariance controls and `Clean FPR > 25%` caricature red flag.
  - **Movin et al.** (*Same Outcomes, Different Journeys*, arXiv:2604.07929): Motivated our **Transition Top-k Jaccard** and **Step-Count Wasserstein-1 ($W_1$)** trajectory diagnostics.
  - **Maiorano** (*Proxy-Validated UX Micro-Simulations*, arXiv:2608.13563): Motivated our **Weighted-Jaccard with bootstrap 95% CIs** for issue-taxonomy alignment.
  - **Lukauskas & Šarkauskaitė** (arXiv:2608.14606) & **Suchecki & Florès** (arXiv:2611.27449): Motivated our Leave-One-Out **Session Discriminator ROC-AUC** separating simulated vs. reference human journeys.
  - **Namazova et al.** (arXiv:2508.07887): Demonstrated the predictive-vs-generative schism on *Centaur*, validating pairing NLL with open-loop multi-step rollouts.
  - **Ziaei** (arXiv:2609.25760): Quantified **Dispersion Retention ($\sigma_r$)** collapse under standard SFT/DPO/GRPO, directly informing our `v1.1` dispersion diagnostics and `v3` training roadmap (Computational Rationality, Contrastive Reflection / *PerceptUI*, *OdysSim* RLVF + *RaR*, and *Tandem Models* — **Kang et al.**, arXiv:2609.22607).
  - **Ian Arawjo** (arXiv:2609.35815), **Huang, Wu & Wang** (arXiv:2502.17773), **Misra** (arXiv:2512.01107), **Armstrong & Mindermann** (2017), and **Skalse & Abate** (2024): Establish our $\rho_P^2 \ge 0.40$ & $N_{\text{lab}} \ge 15$ statistical floor, uncalibrated **Effective Human Sample Size ceiling ($\hat{\kappa}$)**, and IRL identifiability / LLM-judge Type I error safeguards.
- **Open-Source Agentic QA Lineage:** `neuhai/UXAgent`, `garrytan/gstack`, `de6eling/user-testing-agent`, `BarganConstantin/agent-skills`, `alexop/explore-qa`, and `microsoft/playwright`.
