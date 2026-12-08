"""
HumanSim-Bench Statistical, Distributional, Clickstream, Linguistic & Calibration Metrics.

Implements objective, non-circular metrics grounded in 2023-2026 HCI, ML & survey statistics:
  - Clickstream similarity: Levenshtein edit distance, transition Jensen-Shannon distance,
    time-weighted Longest Common Subsequence (ShopCART / SimGym / OmniBehavior)
  - Diversity & homogenization: Exact eigenvalue Vendi Score (Friedman & Dieng),
    Inter- vs. Intra-User behavioral distance ratio (OmniBehavior), Variance Ratio (VR)
  - Non-technical adult voice: Flesch-Kincaid Grade Level, UX-jargon & Assistant-Axis
    contamination rates, Failure Attribution split (Lost in Simulation)
  - Counterfactual & pairwise audits: Order-Consistent Accuracy (WiserUI-Bench CA)
  - Calibration & statistical inference: Human-LLM ECE (Lost in Simulation),
    power-tuned Prediction-Powered Inference (PPI++ — Angelopoulos et al., Science 2023)
    with 95% CIs, Effective Sample Size (ESS), and Trust / Correct / Walk Away gates.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy.linalg import eigvalsh
from scipy.spatial.distance import jensenshannon
from scipy.stats import norm, pearsonr, spearmanr, t as student_t, wasserstein_distance

# ---------------------------------------------------------------------------
# 1. Clickstream & Trajectory Similarity (Layer 1)
# ---------------------------------------------------------------------------

def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact token-level Levenshtein edit distance between two action sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def normalized_levenshtein_similarity(seq_a: Sequence[str], seq_b: Sequence[str]) -> float:
    denom = max(len(seq_a), len(seq_b))
    if denom == 0:
        return 1.0
    return round(1.0 - (levenshtein_distance(seq_a, seq_b) / denom), 4)


def time_weighted_lcs(
    seq_a: Sequence[tuple[str, float]],
    seq_b: Sequence[tuple[str, float]],
) -> float:
    """
    Time-weighted Longest Common Subsequence (0.0 to 1.0) pairing action identity
    with inter-action dwell time similarity exp(-|log(1+t_a) - log(1+t_b)|).
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0.0
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        act_a, t_a = seq_a[i - 1]
        la = math.log1p(max(0.0, float(t_a)))
        for j in range(1, m + 1):
            act_b, t_b = seq_b[j - 1]
            if act_a == act_b:
                w = math.exp(-abs(la - math.log1p(max(0.0, float(t_b)))))
                dp[i, j] = dp[i - 1, j - 1] + w
            else:
                dp[i, j] = max(dp[i - 1, j], dp[i, j - 1])
    return round(float(dp[n, m] / max(n, m)), 4)


def transition_js_distance(
    trajs_a: Sequence[Sequence[str]],
    trajs_b: Sequence[Sequence[str]],
) -> float:
    """
    Jensen-Shannon distance (0.0 = identical, 1.0 = disjoint) over first-order
    Markov page/action transition probabilities (with START/END sentinels).
    """
    counts_a: Counter[tuple[str, str]] = Counter()
    counts_b: Counter[tuple[str, str]] = Counter()
    for seq in trajs_a:
        padded = ["<START>", *seq, "<END>"]
        for u, v in zip(padded[:-1], padded[1:]):
            counts_a[(u, v)] += 1
    for seq in trajs_b:
        padded = ["<START>", *seq, "<END>"]
        for u, v in zip(padded[:-1], padded[1:]):
            counts_b[(u, v)] += 1

    vocab = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    if not vocab:
        return 0.0
    pa = np.array([counts_a.get(k, 0) for k in vocab], dtype=np.float64)
    pb = np.array([counts_b.get(k, 0) for k in vocab], dtype=np.float64)
    pa = (pa + 1e-9) / (pa.sum() + 1e-9 * len(vocab))
    pb = (pb + 1e-9) / (pb.sum() + 1e-9 * len(vocab))
    # base=2 bounds JS distance strictly inside [0, 1]
    return round(float(jensenshannon(pa, pb, base=2.0)), 4)


def distribution_js_distance(counts_a: dict[str, float], counts_b: dict[str, float]) -> float:
    """Jensen-Shannon distance (base 2, [0, 1]) between two categorical action distributions."""
    keys = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    if not keys:
        return 0.0
    pa = np.array([max(0.0, float(counts_a.get(k, 0.0))) for k in keys], dtype=np.float64)
    pb = np.array([max(0.0, float(counts_b.get(k, 0.0))) for k in keys], dtype=np.float64)
    if pa.sum() <= 0 and pb.sum() <= 0:
        return 0.0
    pa = (pa + 1e-9) / (pa.sum() + 1e-9 * len(keys))
    pb = (pb + 1e-9) / (pb.sum() + 1e-9 * len(keys))
    return round(float(jensenshannon(pa, pb, base=2.0)), 4)


def human_normalized_gap(
    sim_trajs: Sequence[Sequence[str]],
    human_trajs: Sequence[Sequence[str]],
) -> float:
    """
    COGENT (Microsoft, arXiv:2611.31559) Human-Normalized Gap (HNG):
      HNG = mean_norm_edit_dist(sim, human) / mean_norm_edit_dist(human, human)
    HNG near 1.0 indicates parity with natural human-to-human journey diversity;
    HNG >> 1.0 signals mechanically alien trajectories.
    """
    if not sim_trajs or len(human_trajs) < 2:
        return 0.0

    def _norm_dist(a: Sequence[str], b: Sequence[str]) -> float:
        denom = max(len(a), len(b))
        return 0.0 if denom == 0 else levenshtein_distance(a, b) / float(denom)

    sh_dists = [_norm_dist(s, h) for s in sim_trajs for h in human_trajs]
    hh_dists = [
        _norm_dist(human_trajs[i], human_trajs[j])
        for i in range(len(human_trajs))
        for j in range(i + 1, len(human_trajs))
    ]
    mean_hh = float(np.mean(hh_dists)) if hh_dists else 0.0
    if mean_hh <= 1e-9:
        return round(float(np.mean(sh_dists)), 4)
    return round(float(np.mean(sh_dists)) / mean_hh, 4)


def transition_top_k_jaccard(
    trajs_a: Sequence[Sequence[str]],
    trajs_b: Sequence[Sequence[str]],
    k: int = 10,
) -> float:
    """
    Same Outcomes, Different Journeys (Movin et al., arXiv:2604.07929):
    Jaccard overlap between the top-k most frequent directed action transitions.
    """
    ca: Counter[tuple[str, str]] = Counter()
    cb: Counter[tuple[str, str]] = Counter()
    for seq in trajs_a:
        p = ["<START>", *seq, "<END>"]
        ca.update(zip(p[:-1], p[1:]))
    for seq in trajs_b:
        p = ["<START>", *seq, "<END>"]
        cb.update(zip(p[:-1], p[1:]))
    top_a = {edge for edge, _ in ca.most_common(k)}
    top_b = {edge for edge, _ in cb.most_common(k)}
    union = top_a | top_b
    if not union:
        return 1.0
    return round(len(top_a & top_b) / float(len(union)), 4)


def step_count_wasserstein_1(
    sim_lengths: Sequence[float],
    human_lengths: Sequence[float],
) -> float:
    """Wasserstein-1 (Earth Mover's) distance between simulated and human session step counts."""
    if not sim_lengths or not human_lengths:
        return 0.0
    return round(float(wasserstein_distance(sim_lengths, human_lengths)), 4)


def weighted_jaccard_with_ci(
    counts_a: dict[str, float],
    counts_b: dict[str, float],
    *,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Proxy-Validated UX Micro-Simulations (Maiorano, arXiv:2608.13563):
    Weighted-Jaccard W = sum_c min(p_c, q_c) / sum_c max(p_c, q_c) over normalized
    friction-category distributions with bootstrap 95% CI (unlike unweighted top-k
    Jaccard, catches severe distributional mismatch).
    """
    keys = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    if not keys:
        return {"weighted_jaccard": 0.0, "ci_95": [0.0, 0.0]}
    va = np.array([max(0.0, float(counts_a.get(k, 0.0))) for k in keys], dtype=np.float64)
    vb = np.array([max(0.0, float(counts_b.get(k, 0.0))) for k in keys], dtype=np.float64)
    if va.sum() <= 0 or vb.sum() <= 0:
        return {"weighted_jaccard": 0.0, "ci_95": [0.0, 0.0]}
    pa = va / va.sum()
    pb = vb / vb.sum()

    def _wj(p: np.ndarray, q: np.ndarray) -> float:
        denom = float(np.sum(np.maximum(p, q)))
        return float(np.sum(np.minimum(p, q)) / denom) if denom > 0 else 0.0

    point = _wj(pa, pb)
    rng = np.random.default_rng(seed)
    na = max(10, int(round(va.sum()))) if va.sum() >= 2.0 else 50
    nb = max(10, int(round(vb.sum()))) if vb.sum() >= 2.0 else 50
    boots = [
        _wj(rng.multinomial(na, pa) / float(na), rng.multinomial(nb, pb) / float(nb))
        for _ in range(n_bootstrap)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"weighted_jaccard": round(point, 4), "ci_95": [round(float(lo), 4), round(float(hi), 4)]}


def session_discriminator_auc(
    sim_features: Sequence[Sequence[float]],
    human_features: Sequence[Sequence[float]],
) -> float:
    """
    Lightweight Leave-One-Out linear Fisher/ridge discriminator AUC separating
    simulated sessions from real/reference human sessions (Lukauskas & Sarkauskaite 2026;
    Same Outcomes, Different Journeys 2026).
    AUC ~ 0.50 = indistinguishable; AUC -> 1.0 = mechanically alien behavior.
    """
    xs = np.asarray(sim_features, dtype=np.float64)
    xh = np.asarray(human_features, dtype=np.float64)
    if xs.ndim != 2 or xh.ndim != 2 or len(xs) < 2 or len(xh) < 2:
        return 0.5
    X = np.vstack([xs, xh])
    y = np.array([1] * len(xs) + [0] * len(xh), dtype=np.int32)
    n, d = X.shape
    # Standardize features cleanly
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xz = (X - mu) / sd

    scores = np.zeros(n, dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xtr, ytr = Xz[mask], y[mask]
        m1 = Xtr[ytr == 1].mean(axis=0)
        m0 = Xtr[ytr == 0].mean(axis=0)
        cov = np.cov(Xtr, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        w = np.linalg.solve(cov + 0.5 * eye, (m1 - m0))
        scores[i] = float(Xz[i] @ w)

    # Exact Mann-Whitney U ROC-AUC
    pos = scores[y == 1]
    neg = scores[y == 0]
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return round(wins / float(len(pos) * len(neg)), 4)


def item_difficulty_spearman(
    sim_scores: Sequence[float],
    expected_difficulty_ranks: Sequence[float],
) -> dict[str, float]:
    """
    CBUS (Balog & Bakken, arXiv:2608.30033) Item-Difficulty Spearman Rank Correlation:
    Verifies the simulator reproduces WHICH screens/items are genuinely harder for
    non-technical adults rather than injecting uniform random errors (r_s ~ 0.07).
    """
    if len(sim_scores) < 3 or len(sim_scores) != len(expected_difficulty_ranks):
        return {"spearman_rho": 0.0, "p_value": 1.0}
    if float(np.std(sim_scores)) <= 1e-12 or float(np.std(expected_difficulty_ranks)) <= 1e-12:
        return {"spearman_rho": 0.0, "p_value": 1.0}
    res = spearmanr(sim_scores, expected_difficulty_ranks)
    rho = 0.0 if math.isnan(float(res.statistic)) else float(res.statistic)
    pval = 1.0 if math.isnan(float(res.pvalue)) else float(res.pvalue)
    return {"spearman_rho": round(rho, 4), "p_value": round(pval, 4)}


def effective_human_sample_size_kappa(
    y_human: Sequence[float],
    f_human: Sequence[float],
) -> float:
    """
    Huang, Wu & Wang (arXiv:2502.17773) Effective Human Sample Size ceiling (kappa-hat):
      kappa_hat = Var(Y_human) / MSE(f_human, Y_human)
    Quantifies the asymptotic maximum number of real human respondents the uncalibrated
    simulator alone is worth before systematic bias dominates Monte Carlo variance.
    """
    yh = np.asarray(y_human, dtype=np.float64)
    fh = np.asarray(f_human, dtype=np.float64)
    if len(yh) < 3 or len(yh) != len(fh):
        return 0.0
    var_y = float(np.var(yh, ddof=1))
    mse = float(np.mean((fh - yh) ** 2))
    if mse <= 1e-12:
        return 999.0
    return round(var_y / mse, 2)


# ---------------------------------------------------------------------------
# 2. Diversity, Variance Collapse & Homogenization (Layer 3)
# ---------------------------------------------------------------------------

def _extract_features(text: str) -> Counter[str]:
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    words = re.findall(r"[a-z0-9']+", clean)
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 1
    for a, b in zip(words[:-1], words[1:]):
        feats[f"b:{a}_{b}"] += 1
    # Character 4-grams capture phrasing/morphological similarity even across typos
    padded = f" {clean} "
    for i in range(max(0, len(padded) - 3)):
        feats[f"c:{padded[i:i+4]}"] += 1
    return feats


def tfidf_cosine_matrix(texts: Sequence[str]) -> np.ndarray:
    """Deterministic L2-normalized TF-IDF cosine kernel matrix (zero LLM self-bias)."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    doc_feats = [_extract_features(t) for t in texts]
    df: Counter[str] = Counter()
    for f in doc_feats:
        for k in f.keys():
            df[k] += 1
    vocab = {k: idx for idx, k in enumerate(sorted(df.keys()))}
    if not vocab:
        return np.ones((n, n), dtype=np.float64)

    mat = np.zeros((n, len(vocab)), dtype=np.float64)
    for row_idx, f in enumerate(doc_feats):
        for k, cnt in f.items():
            idf = math.log((1.0 + n) / (1.0 + df[k])) + 1.0
            mat[row_idx, vocab[k]] = (1.0 + math.log(cnt)) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    mat = mat / norms
    sim = mat @ mat.T
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def vendi_score(texts: Sequence[str]) -> float:
    """
    Exact Vendi Score (Friedman & Dieng, TMLR 2023):
      VS(K) = exp( -sum_i lambda_i * log(lambda_i) )
    where lambda_i are eigenvalues of K / n.
    Range: [1.0, n]. Values near 1.0 signal severe semantic mode collapse.
    """
    n = len(texts)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    sim = tfidf_cosine_matrix(texts)
    eigs = eigvalsh(sim / float(n))
    eigs = eigs[eigs > 1e-12]
    entropy = -float(np.sum(eigs * np.log(eigs)))
    return round(float(math.exp(entropy)), 4)


def inter_vs_intra_user_ratio(persona_to_texts: dict[str, Sequence[str]]) -> dict[str, float]:
    """
    OmniBehavior (NeurIPS 2026) persona homogenization check:
    Compares mean semantic distance between DIFFERENT sub-personas (inter-user)
    against mean distance across repeated runs of the SAME sub-persona (intra-user).
    Real populations satisfy ratio = inter / intra > 1.0; collapsed LLMs overlap (<= 1.0).
    """
    flat_texts: list[str] = []
    owners: list[str] = []
    for persona, texts in persona_to_texts.items():
        for t in texts:
            flat_texts.append(t)
            owners.append(persona)
    n = len(flat_texts)
    if n < 2:
        return {"intra_distance": 0.0, "inter_distance": 0.0, "ratio": 0.0}

    sim = tfidf_cosine_matrix(flat_texts)
    intra: list[float] = []
    inter: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = 1.0 - float(sim[i, j])
            if owners[i] == owners[j]:
                intra.append(dist)
            else:
                inter.append(dist)

    mean_intra = float(np.mean(intra)) if intra else 0.0
    mean_inter = float(np.mean(inter)) if inter else 0.0
    ratio = (mean_inter / mean_intra) if mean_intra > 1e-9 else (1.0 if mean_inter == 0 else 9.99)
    return {
        "intra_distance": round(mean_intra, 4),
        "inter_distance": round(mean_inter, 4),
        "ratio": round(ratio, 4),
    }


def variance_ratio(pred_scores: Sequence[float], true_scores: Sequence[float]) -> float:
    """Variance Ratio VR = std(pred) / std(true). VR < 1.0 measures variance collapse."""
    if len(pred_scores) < 2 or len(true_scores) < 2:
        return 0.0
    s_pred = float(np.std(pred_scores, ddof=1))
    s_true = float(np.std(true_scores, ddof=1))
    if s_true <= 1e-12:
        return 0.0
    return round(s_pred / s_true, 4)


# ---------------------------------------------------------------------------
# 3. Non-Technical Readability, Tone & Failure Attribution (Section 2 & Layer 3)
# ---------------------------------------------------------------------------

def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def flesch_kincaid_grade(text: str) -> float:
    """Standard Flesch-Kincaid Grade Level (target ~4.0-9.0 for everyday spoken feedback)."""
    clean = text.strip()
    if not clean:
        return 0.0
    sentences = [s for s in re.split(r"[.!?]+", clean) if re.search(r"[a-zA-Z0-9]", s)]
    words = re.findall(r"[A-Za-z']+", clean)
    if not words:
        return 0.0
    n_sent = max(1, len(sentences))
    n_words = len(words)
    n_syll = sum(_count_syllables(w) for w in words)
    grade = 0.39 * (n_words / n_sent) + 11.8 * (n_syll / n_words) - 15.59
    return round(max(0.0, grade), 2)


UX_JARGON_RE = re.compile(
    r"\b(DOM|HTTP|API|JSON|CSS|CTA|modal|toast|viewport|responsive|affordance|"
    r"breadcrumb|hover state|visual hierarchy|card heights?|onboarding flow|"
    r"validation error|friction point|usability|heuristic|UX|UI|ARIA|cognitive load)\b",
    re.I,
)
ASSISTANT_AXIS_RE = re.compile(
    r"\b(while\b[^.?!]{0,60}\b(generally|intuitive|clean|nice|solid|great)|"
    r"it (would|might) be (helpful|nice|useful|beneficial)|"
    r"generally intuitive|user-friendly|well-organized|well-structured|"
    r"streamlined|seamless|thoughtfully designed|clean interface|clearer indication|"
    r"I appreciate (that|how)|overall,?\s+(this|it|the app)|happy to help|apologize)\b",
    re.I,
)
SELF_BLAME_RE = re.compile(
    r"\b(did i (miss|forget|click|mess|do)|maybe i('m| am) (doing|missing|not)|"
    r"my fault|i must have|am i supposed to|i don't know how|i'm confused|"
    r"i probably|what am i doing wrong|not sure if i)\b",
    re.I,
)
SYSTEM_BLAME_RE = re.compile(
    r"\b(scam|broken|terrible|awful|bad website|garbage|shady|sketchy|"
    r"doesn't work|won't let me|wiped|disappeared|red flag|trapped|buggy|glitch)\b",
    re.I,
)


def linguistic_audit(texts: Sequence[str]) -> dict[str, Any]:
    """Audit readability grade, UX jargon leakage, Assistant-Axis bleed, and blame attribution."""
    if not texts:
        return {
            "mean_fk_grade": 0.0,
            "ux_jargon_rate": 0.0,
            "assistant_axis_rate": 0.0,
            "mean_word_count": 0.0,
            "attribution_split": {"self_blame_pct": 0.0, "system_blame_pct": 0.0, "neutral_pct": 0.0},
        }
    grades = [flesch_kincaid_grade(t) for t in texts]
    word_counts = [len(re.findall(r"[A-Za-z0-9']+", t)) for t in texts]
    jargon_hits = sum(1 for t in texts if UX_JARGON_RE.search(t))
    assist_hits = sum(1 for t in texts if ASSISTANT_AXIS_RE.search(t))

    self_b = 0
    sys_b = 0
    neutral = 0
    for t in texts:
        has_self = bool(SELF_BLAME_RE.search(t))
        has_sys = bool(SYSTEM_BLAME_RE.search(t))
        if has_self and not has_sys:
            self_b += 1
        elif has_sys and not has_self:
            sys_b += 1
        elif has_self and has_sys:
            # Mixed reaction (e.g., blames self first then blames site)
            self_b += 1
        else:
            neutral += 1

    n = len(texts)
    return {
        "mean_fk_grade": round(float(np.mean(grades)), 2),
        "std_fk_grade": round(float(np.std(grades, ddof=1)) if n > 1 else 0.0, 2),
        "ux_jargon_rate": round(jargon_hits / n, 4),
        "assistant_axis_rate": round(assist_hits / n, 4),
        "mean_word_count": round(float(np.mean(word_counts)), 1),
        "attribution_split": {
            "self_blame_pct": round((self_b / n) * 100.0, 1),
            "system_blame_pct": round((sys_b / n) * 100.0, 1),
            "neutral_pct": round((neutral / n) * 100.0, 1),
        },
    }


# ---------------------------------------------------------------------------
# 4. Pairwise Order-Consistent Accuracy (WiserUI-Bench CA, Layer 2)
# ---------------------------------------------------------------------------

def order_consistent_accuracy(
    trials: Sequence[dict[str, str]],
) -> dict[str, float]:
    """
    Compute WiserUI-Bench Consistent Accuracy (CA) and position-bias diagnostics.
    Each trial dict has:
      - `true_winner`: "A" or "B" (canonical underlying variant)
      - `pick_when_ab`: "A" | "B" | "UNKNOWN" (underlying variant picked when A shown first)
      - `pick_when_ba`: "A" | "B" | "UNKNOWN" (underlying variant picked when B shown first)
      - `raw_slot_ab`: "FIRST" | "SECOND" | "UNKNOWN"
      - `raw_slot_ba`: "FIRST" | "SECOND" | "UNKNOWN"
    """
    n = len(trials)
    if n == 0:
        return {
            "consistent_accuracy": 0.0,
            "ab_order_accuracy": 0.0,
            "ba_order_accuracy": 0.0,
            "order_flip_rate": 0.0,
            "first_position_preference_rate": 0.5,
            "second_position_preference_rate": 0.5,
        }

    ca = 0
    ab_ok = 0
    ba_ok = 0
    flips = 0
    first_picks = 0
    second_picks = 0
    valid_slot_picks = 0

    for t in trials:
        w = t["true_winner"]
        p_ab = t["pick_when_ab"]
        p_ba = t["pick_when_ba"]
        if p_ab == w:
            ab_ok += 1
        if p_ba == w:
            ba_ok += 1
        if p_ab == w and p_ba == w:
            ca += 1
        if p_ab != p_ba:
            flips += 1
        for slot in (t.get("raw_slot_ab"), t.get("raw_slot_ba")):
            if slot == "FIRST":
                first_picks += 1
                valid_slot_picks += 1
            elif slot == "SECOND":
                second_picks += 1
                valid_slot_picks += 1

    return {
        "consistent_accuracy": round(ca / n, 4),
        "ab_order_accuracy": round(ab_ok / n, 4),
        "ba_order_accuracy": round(ba_ok / n, 4),
        "order_flip_rate": round(flips / n, 4),
        "first_position_preference_rate": round(first_picks / max(1, valid_slot_picks), 4),
        "second_position_preference_rate": round(second_picks / max(1, valid_slot_picks), 4),
    }


# ---------------------------------------------------------------------------
# 5. Calibration & Prediction-Powered Inference (PPI++ — Layer 4)
# ---------------------------------------------------------------------------

def human_llm_ece(
    human_outcomes: Sequence[float],
    sim_outcomes: Sequence[float],
    strata: Sequence[str],
) -> float:
    """
    Lost in Simulation (ACL 2026) Human-LLM Expected Calibration Error (in percentage points
    if outcomes are in [0, 1], or raw units scaled x100 for binary rates):
      ECE = sum_k (n_k / N) * |mean(Y_k) - mean(f_k)| * 100
    """
    n = len(human_outcomes)
    if n == 0 or n != len(sim_outcomes) or n != len(strata):
        return 0.0
    buckets: dict[str, list[tuple[float, float]]] = {}
    for y, f, s in zip(human_outcomes, sim_outcomes, strata):
        buckets.setdefault(s, []).append((float(y), float(f)))
    ece = 0.0
    for pairs in buckets.values():
        ys = [p[0] for p in pairs]
        fs = [p[1] for p in pairs]
        ece += (len(pairs) / n) * abs(float(np.mean(ys)) - float(np.mean(fs)))
    return round(ece * 100.0, 2)


def ppi_plus_plus_estimate(
    y_human: Sequence[float],
    f_human: Sequence[float],
    f_synth: Sequence[float],
    alpha: float = 0.05,
    unlogged_dropouts: int = 0,
) -> dict[str, Any]:
    """
    Power-tuned Prediction-Powered Inference (PPI++) estimator
    (Angelopoulos et al., Science 2023; Broska, Howes & van Loon, SMR 2025):

      theta_hat = lam * mean(f_synth) + mean(y_human - lam * f_human)
      lam = Cov(y_human, f_human) / ((1 + n/N) * Var(f_human))

    Returns unbiased point estimate, valid (1-alpha) CI, classical baseline CI,
    paired correlation rho, Effective Sample Size (ESS), pure-synthetic bias,
    and Trust / Correct / Walk Away operational gate verdict.
    """
    yh = np.asarray(y_human, dtype=np.float64)
    fh = np.asarray(f_human, dtype=np.float64)
    fs = np.asarray(f_synth, dtype=np.float64)
    n = len(yh)
    N = len(fs)
    if n < 3 or len(fh) != n or N < 1:
        raise ValueError("PPI++ requires n >= 3 paired human observations and N >= 1 synthetic runs.")

    # Use Student-t critical value (df=n-2 accounts for estimating lambda_hat in-sample) for finite-sample n < 30
    df_eff = max(1, n - 2)
    z = float(student_t.ppf(1.0 - alpha / 2.0, df=df_eff)) if n < 30 else float(norm.ppf(1.0 - alpha / 2.0))
    classical_z = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1)) if n < 30 else float(norm.ppf(1.0 - alpha / 2.0))
    classical_mean = float(np.mean(yh))
    classical_var = float(np.var(yh, ddof=1)) / n
    classical_se = math.sqrt(max(0.0, classical_var))

    synth_mean = float(np.mean(fs))
    var_fh = float(np.var(fh, ddof=1))
    var_fs = float(np.var(fs, ddof=1)) if N > 1 else var_fh

    if var_fh > 1e-12 and float(np.std(yh, ddof=1)) > 1e-12:
        cov_yf = float(np.cov(yh, fh, ddof=1)[0, 1])
        rho = float(pearsonr(yh, fh)[0])
        lam = cov_yf / ((1.0 + n / float(N)) * var_fh)
    else:
        rho = 0.0
        lam = 0.0

    rectifier = yh - lam * fh
    theta_ppi = lam * synth_mean + float(np.mean(rectifier))
    rect_ddof = 2 if (n > 3 and abs(lam) > 1e-12) else 1
    var_ppi = (float(np.var(rectifier, ddof=rect_ddof)) / n) + ((lam ** 2) * var_fs / float(N))
    se_ppi = math.sqrt(max(0.0, var_ppi))

    # Effective Sample Size gained over classical n-human mean
    ess_empirical = (n * classical_var / var_ppi) if var_ppi > 1e-12 else float(n)
    denom_theo = max(1e-6, 1.0 - (N / float(N + n)) * (rho ** 2))
    ess_theoretical = n / denom_theo

    # Operational Trust / Correct / Walk Away Gate (Arawjo 2026 rho^2 >= 0.40 & N_lab >= 15; Tigre & Souto 2026)
    r_sq = rho ** 2
    kappa_hat = effective_human_sample_size_kappa(yh, fh)
    dispersion_retention = round(
        float(np.std(fs, ddof=1)) / max(1e-9, float(np.std(yh, ddof=1))), 4
    ) if (N > 1 and float(np.std(yh, ddof=1)) > 1e-12) else 0.0

    gate_reasons: list[str] = []
    if unlogged_dropouts > 0:
        gate = "WALK_AWAY"
        gate_reasons.append(
            f"MNAR risk: {unlogged_dropouts} human dropout(s) were excluded instead of scored as non-completions."
        )
    elif r_sq < 0.25 or rho < 0.50:
        gate = "WALK_AWAY"
        gate_reasons.append(
            f"Weak alignment rho={rho:.3f} (rho^2={r_sq:.3f} < 0.25; Arawjo surrogate floor is 0.40). Do not rely on simulator."
        )
    elif r_sq < 0.40 or rho < 0.70:
        gate = "CORRECT_VIA_PPI++"
        gate_reasons.append(
            f"Moderate alignment rho={rho:.3f} (rho^2={r_sq:.3f}): never use raw synthetic averages; report PPI++ debiased CI only."
        )
    else:
        gate = "TRUST_WITH_PPI++"
        gate_reasons.append(
            f"Strong alignment rho={rho:.3f} (rho^2={r_sq:.3f} >= 0.40): PPI++ lifts effective sample size from n={n} to ESS={ess_empirical:.1f} (uncalibrated ceiling kappa_hat={kappa_hat})."
        )
    if n < 15:
        gate_reasons.append(f"Note: n={n} is below Arawjo (2026) recommended statistical floor N_lab >= 15.")

    return {
        "n_human": n,
        "N_synth": N,
        "paired_rho": round(rho, 4),
        "r_squared": round(r_sq, 4),
        "lambda_hat": round(lam, 4),
        "classical_mean": round(classical_mean, 4),
        "classical_ci": [round(classical_mean - classical_z * classical_se, 4), round(classical_mean + classical_z * classical_se, 4)],
        "raw_synthetic_mean": round(synth_mean, 4),
        "raw_synthetic_bias": round(synth_mean - theta_ppi, 4),
        "ppi_mean": round(theta_ppi, 4),
        "ppi_ci": [round(theta_ppi - z * se_ppi, 4), round(theta_ppi + z * se_ppi, 4)],
        "ci_width_reduction_pct": round((1.0 - (se_ppi / classical_se)) * 100.0, 1) if classical_se > 1e-12 else 0.0,
        "ess_empirical": round(ess_empirical, 1),
        "ess_theoretical": round(ess_theoretical, 1),
        "uncalibrated_kappa_hat": kappa_hat,
        "dispersion_retention_sigma_r": dispersion_retention,
        "operational_gate": gate,
        "gate_reasons": gate_reasons,
    }
