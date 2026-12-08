# HumanSim-Bench v1.0

Publication-grade, zero-circular-judge evaluation benchmark for simulated human app user models (`CustomerVLM-7B` and future iterations), grounded in:

- **Distributional & Likelihood Evaluation** (*Centaur* / Binz et al., *Nature* 2025): Held-out token-level NLL & Perplexity across `Psych-101`, `WildChat-1M`, held-out UX traces, and brand-new OOD non-technical adult UX utterances; Human-vs-Generated Perplexity ratio; Held-out DPO Naturalness Preference accuracy & log-likelihood margins.
- **Layer 1 — Passive Telemetry & Multi-Step Visual Funnels** (*ShopCART*, *SimGym*, *OmniBehavior*, PIAAC Cycle 1/2): Real pixel-rendered 6-funnel replay, abandonment calibration vs. task-completion bias, macro-action Jensen-Shannon distance, clickstream Levenshtein similarity, first-order Markov transition JS distance, time-weighted LCS, frustration localization, plus `--telemetry-file` support for plugging in real production clickstreams.
- **Layer 2 — Controlled UI & Copy Perturbations** (*UXBench*, *uxWeb*, *WiserUI-Bench*, *SimGym*): Planted Defect Recall vs. Clean-Baseline False-Positive Rate + Report-Conditioned Actionability; Plain-Language vs. Jargon/Dense sensitivity delta; Order-Consistent Pairwise UI A/B Accuracy (`CA`) & position-bias flip rate; Persona & Episodic Memory ablations.
- **Layer 3 — Variance, Homogenization & Cross-Surface Audits** (*Vendi Score*, *OmniBehavior*, *Agent PersonaBench*, *Lost in Simulation*, *Assistant-Axis*): Exact eigenvalue Vendi Score, Inter- vs. Intra-User behavioral distance ratio, Flesch-Kincaid Grade Level, UX-jargon & Assistant-Axis bleed, failure attribution split (self-blame vs. system-blame), SUS Variance Ratio (`VR`), and Survey-to-UI Cross-Surface Adherence Drift.
- **Layer 4 — Small Held-Out Human Anchor (`n = 15–20`) + Power-Tuned PPI++** (*Angelopoulos et al., Science 2023*; *Krsteski et al., ACL 2026*; *Tigre & Souto 2026*): Ready-to-run PPI++ debiasing CLI (`ppi_calibration.py`), 18-participant `human_anchor_template.jsonl` enforcing the 60–80% held-out rectification budget and MNAR dropout retention, stratified Human–LLM ECE, ESS, and `TRUST_WITH_PPI++` / `CORRECT_VIA_PPI++` / `WALK_AWAY` operational gates.

## Commands

```bash
cd model

# 1. Verify all pure-math & statistical unit tests (incl. 200-trial PPI++ coverage)
uv run python -m benchmark.test_benchmark_math

# 2. Fast dry-run verification of the entire 4-layer pipeline (no GPU weights loaded)
uv run python -m benchmark.runner --dry-run

# 3. Full live 3-arm head-to-head benchmark on Apple Silicon MLX GPU
uv run python -m benchmark.runner

# 4. Run Layer 4 PPI++ calibration once you log 15-20 real non-technical adult sessions
uv run python -m benchmark.ppi_calibration \
  --human-anchor benchmark/human_anchor_template.jsonl \
  --synth-runs artifacts/humansim_bench_results.json \
  --arm customervlm_v1_sitalign
```
