"""Figures for the notebook, report and slides."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HC_COLOR = "#3B7DD8"
SZ_COLOR = "#D9534F"
GROUP_NAMES = {0: "Healthy controls", 1: "Schizophrenia"}
FEATURE_LABELS = {
    "mean_fix_dur": "Mean fixation duration (ms)",
    "mean_sacc_amp": "Mean saccade amplitude (px)",
    "n_fix_per_img": "Fixations per image",
    "scanpath_len": "Scan-path length per image (px)",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    }
)


def group_strip(ax, feats: pd.DataFrame, feature: str, seed: int = 0) -> None:
    """Box plot per group with every subject shown as a jittered dot."""
    rng = np.random.default_rng(seed)
    data = [feats.loc[feats.label == g, feature].dropna() for g in (0, 1)]
    bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 1.5})
    for patch, c in zip(bp["boxes"], (HC_COLOR, SZ_COLOR)):
        patch.set_facecolor(c)
        patch.set_alpha(0.25)
        patch.set_edgecolor(c)
    for i, (vals, c) in enumerate(zip(data, (HC_COLOR, SZ_COLOR)), start=1):
        x = i + rng.uniform(-0.15, 0.15, len(vals))
        ax.scatter(x, vals, s=14, color=c, alpha=0.7, linewidths=0)
    ax.set_xticks([1, 2], [f"{GROUP_NAMES[g]}\n(n={len(d)})" for g, d in zip((0, 1), data)])
    ax.set_ylabel(FEATURE_LABELS.get(feature, feature))


def fig_primary_features(feats: pd.DataFrame, comparison: pd.DataFrame, path=None):
    """The two pre-registered markers, side by side, with d and p in each title."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, f in zip(axes, ["mean_fix_dur", "mean_sacc_amp"]):
        group_strip(ax, feats, f)
        row = comparison.set_index("feature").loc[f]
        ax.set_title(f"d = {row.cohens_d:.2f}, Holm p {_fmt_p(row.p_holm)}", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_all_features(feats: pd.DataFrame, comparison: pd.DataFrame, path=None):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, f in zip(axes, FEATURE_LABELS):
        group_strip(ax, feats, f)
        row = comparison.set_index("feature").loc[f]
        ax.set_title(f"d = {row.cohens_d:.2f}, Holm p {_fmt_p(row.p_holm)}", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_effect_sizes(comparison: pd.DataFrame, path=None):
    """Cohen's d (SZ - HC) with bootstrap 95% CI for every feature."""
    c = comparison.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(c))
    colors = [SZ_COLOR if d > 0 else HC_COLOR for d in c.cohens_d]
    ax.errorbar(c.cohens_d, y, xerr=[c.cohens_d - c.d_ci_low, c.d_ci_high - c.cohens_d],
                fmt="none", ecolor="gray", capsize=4)
    ax.scatter(c.cohens_d, y, color=colors, s=60, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, [FEATURE_LABELS.get(f, f) for f in c.feature])
    ax.set_xlabel("Cohen's d (schizophrenia minus controls), 95% bootstrap CI")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_roc(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path=None):
    """ROC curves from out-of-fold predictions, one per feature set."""
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    palette = ["#2E7D32", "#7B1FA2", "#EF6C00", "#455A64"]
    for (name, (fpr, tpr, auc)), col in zip(curves.items(), palette):
        ax.plot(fpr, tpr, color=col, linewidth=2, label=f"{name} (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_aspect("equal")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_permutation(perm: dict, path=None):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(perm["null"], bins=30, color="lightgray", edgecolor="white")
    ax.axvline(perm["observed_auc"], color=SZ_COLOR, linewidth=2.5,
               label=f"Observed AUC = {perm['observed_auc']:.2f}")
    ax.set_xlabel("Mean cross-validated AUC with shuffled labels")
    ax.set_ylabel("Count")
    ax.set_title(f"Permutation test: p {_fmt_p(perm['p_value'])}", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_scanpaths(fixations: pd.DataFrame, image: str, subjects: dict[int, str], path=None):
    """Scan paths of one HC and one SZ subject on the same image (screen coordinates)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (label, subj) in zip(axes, subjects.items()):
        t = fixations[(fixations.subject == subj) & (fixations.IMAGE == image)].sort_values("FIX_INDEX")
        c = SZ_COLOR if label else HC_COLOR
        ax.plot(t.FIX_X, t.FIX_Y, "-", color=c, alpha=0.5, linewidth=1)
        ax.scatter(t.FIX_X, t.FIX_Y, s=t.FIX_DURATION / 3, color=c, alpha=0.6, edgecolors="white")
        ax.set_xlim(0, 1024)
        ax.set_ylim(768, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("lightgray")
        ax.set_title(f"{GROUP_NAMES[label]} (subject {subj})", fontsize=10)
    fig.suptitle(f"Image {image}: dot size = fixation duration", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def _fmt_p(p: float) -> str:
    return "< .001" if p < 0.001 else f"= {p:.3f}"
