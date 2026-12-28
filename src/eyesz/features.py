"""Per-subject eye-movement features.

The two primary markers come from Zhang et al. (2024, Schizophrenia Bulletin), who
found that people at clinical high risk who later converted to psychosis had
*longer fixations* and *smaller saccades* during free viewing.

EMS gives fixations, not raw gaze samples, so a saccade is taken as the jump
between two consecutive fixations on the same image, and its amplitude is the
Euclidean distance between them in pixels.

Primary features (pre-registered in the proposal)
    mean_fix_dur     mean fixation duration (ms)
    mean_sacc_amp    mean saccade amplitude (px)

Secondary features
    n_fix_per_img    mean number of fixations per image
    scanpath_len     mean total scan-path length per image (px)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRIMARY_FEATURES = ["mean_fix_dur", "mean_sacc_amp"]
SECONDARY_FEATURES = ["n_fix_per_img", "scanpath_len"]
ALL_FEATURES = PRIMARY_FEATURES + SECONDARY_FEATURES


def saccade_amplitudes(trial: pd.DataFrame) -> np.ndarray:
    """Distances (px) between consecutive fixations of one subject on one image.

    ``trial`` must be sorted by fixation index. A trial with fewer than two
    fixations has no saccades and returns an empty array.
    """
    xy = trial[["FIX_X", "FIX_Y"]].to_numpy(dtype=float)
    if len(xy) < 2:
        return np.empty(0)
    return np.linalg.norm(np.diff(xy, axis=0), axis=1)


def trial_features(fixations: pd.DataFrame) -> pd.DataFrame:
    """One row per (subject, image) trial with that trial's summary values."""
    rows = []
    for (subject, image), trial in fixations.groupby(["subject", "IMAGE"], sort=False):
        trial = trial.sort_values("FIX_INDEX")
        amps = saccade_amplitudes(trial)
        rows.append(
            {
                "subject": subject,
                "IMAGE": image,
                "label": int(trial["label"].iloc[0]),
                "n_fix": len(trial),
                "sum_fix_dur": float(trial["FIX_DURATION"].sum()),
                "n_sacc": len(amps),
                "sum_sacc_amp": float(amps.sum()),
                "median_fix_dur": float(trial["FIX_DURATION"].median()),
                "median_sacc_amp": float(np.median(amps)) if len(amps) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def subject_features(fixations: pd.DataFrame) -> pd.DataFrame:
    """One row per subject with the features used in the analysis.

    Means are pooled over all fixations / saccades of the subject (not an
    average of per-image means), so images with more fixations weigh more.
    Median-based versions are kept for the robustness check.
    """
    trials = trial_features(fixations)
    g = trials.groupby("subject")
    feats = pd.DataFrame(
        {
            "label": g["label"].first(),
            "n_images": g.size(),
            "n_fixations": g["n_fix"].sum(),
            "mean_fix_dur": g["sum_fix_dur"].sum() / g["n_fix"].sum(),
            "mean_sacc_amp": g["sum_sacc_amp"].sum() / g["n_sacc"].sum(),
            "n_fix_per_img": g["n_fix"].mean(),
            "scanpath_len": g["sum_sacc_amp"].mean(),
            "median_fix_dur": g["median_fix_dur"].median(),
            "median_sacc_amp": g["median_sacc_amp"].median(),
        }
    )
    feats.index.name = "subject"
    return feats.reset_index()
