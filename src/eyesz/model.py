"""Subject-level classification of SZ vs HC from eye-movement features.

The model is a standardised logistic regression. It is evaluated with repeated
stratified k-fold cross-validation. There is one row per subject, so a subject is
always entirely in the training folds or entirely in the test fold: no leakage
between a subject's trials.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model() -> object:
    """Scaler + logistic regression (scaling is fitted on training folds only)."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def _fold_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, prob),
        "accuracy": accuracy_score(y_true, pred),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
    }


def cross_validate(
    feats: pd.DataFrame,
    features: list[str],
    label_col: str = "label",
    n_splits: int = 5,
    n_repeats: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Repeated stratified k-fold CV. Returns one row of metrics per test fold."""
    X = feats[features].to_numpy(float)
    y = feats[label_col].to_numpy(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        model = make_model().fit(X[tr], y[tr])
        m = _fold_metrics(y[te], model.predict_proba(X[te])[:, 1])
        m["fold"] = i
        rows.append(m)
    return pd.DataFrame(rows)


def cross_validate_predefined(
    feats: pd.DataFrame,
    features: list[str],
    fold_of_subject: dict[str, int],
    label_col: str = "label",
) -> pd.DataFrame:
    """CV on a fixed subject-to-fold assignment (e.g. the 4 folds the EMS authors
    used for their benchmark), so our numbers are comparable with theirs."""
    X = feats[features].to_numpy(float)
    y = feats[label_col].to_numpy(int)
    folds = feats["subject"].map(fold_of_subject).to_numpy()
    if np.isnan(folds.astype(float)).any():
        raise ValueError("Some subjects have no fold assignment")
    rows = []
    for k in sorted(set(folds)):
        te, tr = folds == k, folds != k
        model = make_model().fit(X[tr], y[tr])
        m = _fold_metrics(y[te], model.predict_proba(X[te])[:, 1])
        m["fold"] = int(k)
        rows.append(m)
    return pd.DataFrame(rows)


def summarise_cv(folds: pd.DataFrame) -> pd.Series:
    """Mean and SD of each metric over folds."""
    metrics = ["auc", "accuracy", "sensitivity", "specificity"]
    out = {}
    for m in metrics:
        out[f"{m}_mean"] = folds[m].mean()
        out[f"{m}_sd"] = folds[m].std(ddof=1)
    return pd.Series(out)


def out_of_fold_probabilities(
    feats: pd.DataFrame, features: list[str], label_col: str = "label",
    n_splits: int = 5, seed: int = 0,
) -> np.ndarray:
    """Each subject's predicted probability from the one fold where it was held out.
    Used to draw a single ROC curve."""
    X = feats[features].to_numpy(float)
    y = feats[label_col].to_numpy(int)
    prob = np.empty(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        prob[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return prob


def roc_points(y: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _ = roc_curve(y, prob)
    return fpr, tpr, roc_auc_score(y, prob)


def permutation_test_auc(
    feats: pd.DataFrame,
    features: list[str],
    label_col: str = "label",
    n_permutations: int = 500,
    n_splits: int = 5,
    n_repeats: int = 2,
    seed: int = 0,
) -> dict[str, object]:
    """Is the cross-validated AUC better than chance?

    Shuffles the labels ``n_permutations`` times and recomputes the mean CV AUC
    each time. p = (1 + #null >= observed) / (1 + n_permutations).
    """
    rng = np.random.default_rng(seed)
    observed = cross_validate(feats, features, label_col, n_splits, n_repeats, seed)["auc"].mean()
    null = np.empty(n_permutations)
    shuffled = feats.copy()
    for i in range(n_permutations):
        shuffled[label_col] = rng.permutation(feats[label_col].to_numpy())
        null[i] = cross_validate(shuffled, features, label_col, n_splits, n_repeats, seed + 1 + i)[
            "auc"
        ].mean()
    p = (1 + np.sum(null >= observed)) / (1 + n_permutations)
    return {"observed_auc": float(observed), "null": null, "p_value": float(p)}


def fitted_coefficients(feats: pd.DataFrame, features: list[str], label_col: str = "label") -> pd.Series:
    """Standardised coefficients of the model fitted on all subjects (for interpretation only)."""
    model = make_model().fit(feats[features].to_numpy(float), feats[label_col].to_numpy(int))
    return pd.Series(model[-1].coef_[0], index=features)
