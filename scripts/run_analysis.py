"""Run the full analysis end to end.

Usage
-----
    python scripts/run_analysis.py --data path/to/EMS

Writes tables to results/ and figures to figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eyesz import plots  # noqa: E402
from eyesz.features import ALL_FEATURES, PRIMARY_FEATURES, subject_features  # noqa: E402
from eyesz.io import clean_fixations, load_benchmark_folds, load_fixations  # noqa: E402
from eyesz.model import (  # noqa: E402
    cross_validate,
    cross_validate_predefined,
    fitted_coefficients,
    out_of_fold_probabilities,
    permutation_test_auc,
    roc_points,
    summarise_cv,
)
from eyesz.stats import compare_groups  # noqa: E402

FEATURE_SETS = {
    "Primary (2 markers)": PRIMARY_FEATURES,
    "Fixation duration only": ["mean_fix_dur"],
    "Saccade amplitude only": ["mean_sacc_amp"],
    "All 4 features": ALL_FEATURES,
}


def main(data_dir: Path, n_perm: int) -> None:
    res, fig = ROOT / "results", ROOT / "figures"
    res.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)

    # 1. Load and clean
    raw = load_fixations(data_dir)
    fix = clean_fixations(raw)
    qc = {
        "n_subjects": int(raw.subject.nunique()),
        "n_HC": int(raw.groupby("subject").label.first().eq(0).sum()),
        "n_SZ": int(raw.groupby("subject").label.first().eq(1).sum()),
        "n_images": int(raw.IMAGE.nunique()),
        "n_fixations_raw": int(len(raw)),
        "n_fixations_clean": int(len(fix)),
        "pct_removed_off_screen": float(100 * (1 - len(fix) / len(raw))),
    }

    # 2. Features
    feats = subject_features(fix)
    feats.to_csv(res / "subject_features.csv", index=False)

    # 3. Group comparison (primary first, then all four)
    comp = compare_groups(feats, ALL_FEATURES)
    comp_primary = compare_groups(feats, PRIMARY_FEATURES)
    comp.to_csv(res / "group_comparison_all.csv", index=False)
    comp_primary.to_csv(res / "group_comparison_primary.csv", index=False)

    # 4. Classification
    cv_rows, curves = {}, {}
    y = feats.label.to_numpy()
    for name, fs in FEATURE_SETS.items():
        cv_rows[name] = summarise_cv(cross_validate(feats, fs))
        curves[name] = roc_points(y, out_of_fold_probabilities(feats, fs))
    cv_table = pd.DataFrame(cv_rows).T
    cv_table.to_csv(res / "classification_cv.csv")
    coefs = fitted_coefficients(feats, PRIMARY_FEATURES)

    # 4b. Same model on the authors' own 4-fold split -> comparable with the EMS benchmark
    bench_folds = load_benchmark_folds(data_dir)
    bench = {name: summarise_cv(cross_validate_predefined(feats, fs, bench_folds))
             for name, fs in FEATURE_SETS.items()}
    bench_table = pd.DataFrame(bench).T
    bench_table.to_csv(res / "classification_benchmark_folds.csv")

    perm = permutation_test_auc(feats, PRIMARY_FEATURES, n_permutations=n_perm)
    np.save(res / "permutation_null.npy", perm["null"])

    # 5. Robustness: medians instead of means, and dropping fixations < 80 ms
    robust = {}
    med = feats.rename(columns={"median_fix_dur": "med_fix", "median_sacc_amp": "med_amp"})
    robust["medians"] = compare_groups(med, ["med_fix", "med_amp"])
    feats80 = subject_features(clean_fixations(raw, min_duration_ms=80))
    robust["min_80ms"] = compare_groups(feats80, PRIMARY_FEATURES)
    robust_auc = {
        "medians": summarise_cv(cross_validate(med, ["med_fix", "med_amp"]))["auc_mean"],
        "min_80ms": summarise_cv(cross_validate(feats80, PRIMARY_FEATURES))["auc_mean"],
    }
    pd.concat(robust, names=["check"]).to_csv(res / "robustness.csv")

    # 6. Figures
    plots.fig_primary_features(feats, comp, fig / "fig1_primary_features.png")
    plots.fig_all_features(feats, comp, fig / "fig2_all_features.png")
    plots.fig_effect_sizes(comp, fig / "fig3_effect_sizes.png")
    plots.fig_roc({k: curves[k] for k in ["Primary (2 markers)", "All 4 features"]},
                  fig / "fig4_roc.png")
    plots.fig_permutation(perm, fig / "fig5_permutation.png")
    image = fix.IMAGE.value_counts().index[0]
    # Example subjects: the most typical one in each group (closest to the group
    # median on both primary markers, in z-units), so the picture is not cherry-picked.
    z = (feats[PRIMARY_FEATURES] - feats[PRIMARY_FEATURES].mean()) / feats[PRIMARY_FEATURES].std()
    example = {}
    for g in (0, 1):
        zg = z[feats.label == g]
        example[g] = feats.loc[(zg - zg.median()).pow(2).sum(axis=1).idxmin(), "subject"]
    plots.fig_scanpaths(fix, image, example, fig / "fig0_scanpaths.png")

    summary = {
        "qc": qc,
        "primary_comparison": comp_primary.to_dict(orient="records"),
        "classification": cv_table.to_dict(orient="index"),
        "classification_benchmark_folds": bench_table.to_dict(orient="index"),
        "feature_correlations": feats[ALL_FEATURES].corr().round(3).to_dict(),
        "coefficients_primary": coefs.to_dict(),
        "permutation": {"observed_auc": perm["observed_auc"], "p_value": perm["p_value"],
                        "null_mean": float(perm["null"].mean()),
                        "null_95pct": float(np.percentile(perm["null"], 95)),
                        "n_permutations": n_perm},
        "robustness_auc": robust_auc,
        "scanpath_example": {"image": str(image), "subjects": example},
    }
    (res / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder that holds Train_Valid/")
    ap.add_argument("--n-perm", type=int, default=1000)
    a = ap.parse_args()
    main(a.data, a.n_perm)
