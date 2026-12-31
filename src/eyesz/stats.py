"""Group comparisons: schizophrenia (SZ) vs healthy controls (HC)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with pooled SD; positive when mean(a) > mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled)


def bootstrap_d_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for Cohen's d (resampling within group)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ds[i] = cohens_d(rng.choice(a, len(a)), rng.choice(b, len(b)))
    lo, hi = np.percentile(ds, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def compare_groups(
    feats: pd.DataFrame,
    features: list[str],
    label_col: str = "label",
    n_boot: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare SZ (label 1) with HC (label 0) on each feature.

    For every feature: group means and SDs, Welch's t-test, Mann-Whitney U
    (in case the distributions are skewed), Cohen's d (SZ minus HC) with a
    bootstrap 95% CI, and a Holm-corrected p-value across the features tested.
    """
    sz = feats[feats[label_col] == 1]
    hc = feats[feats[label_col] == 0]
    rows = []
    for f in features:
        a, b = sz[f].dropna().to_numpy(), hc[f].dropna().to_numpy()
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        _, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        lo, hi = bootstrap_d_ci(a, b, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "feature": f,
                "SZ_mean": a.mean(), "SZ_sd": a.std(ddof=1), "SZ_n": len(a),
                "HC_mean": b.mean(), "HC_sd": b.std(ddof=1), "HC_n": len(b),
                "t": t, "p_welch": p_t, "p_mannwhitney": p_u,
                "cohens_d": d, "d_ci_low": lo, "d_ci_high": hi,
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_welch"].to_numpy())
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
