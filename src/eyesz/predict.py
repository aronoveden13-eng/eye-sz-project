"""Score one new subject with the model trained on the labelled EMS subjects.

The output is a research estimate, not a diagnosis: the model separates the two
groups only moderately (cross-validated AUC of about 0.78).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .features import PRIMARY_FEATURES, subject_features
from .io import clean_fixations, read_subject_file
from .model import make_model


def predict_subject(path: str | Path, train: pd.DataFrame) -> dict:
    """Compute the two markers of one subject and the model's probability of SZ.

    Parameters
    ----------
    path : fixation file of one subject, in the EMS format (.xlsx, .xls or .csv)
    train : table with one row per labelled subject (``results/subject_features.csv``)

    If the subject is already in ``train``, their row is left out before fitting,
    so nobody is scored by a model that has seen them. ``out_of_range`` lists the
    markers that lie outside the values seen in training, where the probability
    is less trustworthy.
    """
    raw = read_subject_file(path)
    raw["label"] = -1  # unknown; subject_features needs the column but does not use its value
    fixations = clean_fixations(raw)
    row = subject_features(fixations).iloc[0]
    if row[PRIMARY_FEATURES].isna().any():
        raise ValueError("At least two valid fixations on the same image are needed")

    others = train[train["subject"].astype(str) != row["subject"]]
    model = make_model().fit(others[PRIMARY_FEATURES].to_numpy(float), others["label"].to_numpy(int))
    x = row[PRIMARY_FEATURES].to_numpy(float)
    low, high = others[PRIMARY_FEATURES].min(), others[PRIMARY_FEATURES].max()
    return {
        "subject": row["subject"],
        "n_fixations": int(row["n_fixations"]),
        "n_removed": len(raw) - len(fixations),
        "mean_fix_dur": float(row["mean_fix_dur"]),
        "mean_sacc_amp": float(row["mean_sacc_amp"]),
        "probability_sz": float(model.predict_proba(x.reshape(1, -1))[0, 1]),
        "out_of_range": [f for f in PRIMARY_FEATURES if not low[f] <= row[f] <= high[f]],
        "was_in_training_table": len(others) < len(train),
    }
