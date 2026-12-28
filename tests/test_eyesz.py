"""Unit tests on small hand-made data where the right answer is known."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyesz.features import saccade_amplitudes, subject_features  # noqa: E402
from eyesz.io import clean_fixations, label_from_subject_id  # noqa: E402
from eyesz.model import cross_validate  # noqa: E402
from eyesz.stats import cohens_d, compare_groups, holm  # noqa: E402


def _trial(subject, image, xs, ys, durs, label):
    return pd.DataFrame(
        {
            "subject": subject,
            "IMAGE": image,
            "FIX_INDEX": np.arange(1, len(xs) + 1),
            "FIX_DURATION": durs,
            "FIX_X": xs,
            "FIX_Y": ys,
            "label": label,
        }
    )


def test_labels_follow_subject_id():
    assert label_from_subject_id("101") == 0
    assert label_from_subject_id(199) == 0
    assert label_from_subject_id("200") == 1
    assert label_from_subject_id(305) == 1


def test_saccade_amplitude_is_euclidean_distance():
    t = _trial("1", "a", [0, 3, 3], [0, 4, 10], [100, 100, 100], 0)
    np.testing.assert_allclose(saccade_amplitudes(t), [5.0, 6.0])


def test_single_fixation_has_no_saccade():
    t = _trial("1", "a", [10], [10], [200], 0)
    assert saccade_amplitudes(t).size == 0


def test_saccades_do_not_cross_images():
    # Two images; the jump from the last fixation of image a to the first of b
    # must not count as a saccade.
    data = pd.concat(
        [
            _trial("1", "a", [0, 0], [0, 10], [100, 300], 0),
            _trial("1", "b", [500, 500], [500, 530], [200, 200], 0),
        ]
    )
    f = subject_features(data).iloc[0]
    assert f.mean_sacc_amp == pytest.approx((10 + 30) / 2)
    assert f.mean_fix_dur == pytest.approx(200)
    assert f.n_fix_per_img == pytest.approx(2)
    assert f.scanpath_len == pytest.approx((10 + 30) / 2)


def test_fixation_order_is_respected():
    # Rows given out of order must be sorted by FIX_INDEX before taking distances.
    t = _trial("1", "a", [0, 3, 3], [0, 4, 10], [100, 100, 100], 0).iloc[[2, 0, 1]]
    f = subject_features(t).iloc[0]
    assert f.mean_sacc_amp == pytest.approx(5.5)


def test_clean_drops_off_screen_and_short_fixations():
    t = _trial("1", "a", [10, 2000, 20, 30], [10, 10, 900, 40], [100, 100, 100, 50], 0)
    assert len(clean_fixations(t)) == 2
    assert len(clean_fixations(t, min_duration_ms=80)) == 1


def test_cohens_d_known_value():
    a = np.array([2.0, 4.0, 6.0])
    b = np.array([0.0, 2.0, 4.0])
    assert cohens_d(a, b) == pytest.approx(1.0)


def test_holm_matches_manual():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def _synthetic_subjects(n=60, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    label = np.repeat([0, 1], n // 2)
    return pd.DataFrame(
        {
            "subject": [str(100 + i) if l == 0 else str(200 + i) for i, l in enumerate(label)],
            "label": label,
            "mean_fix_dur": 300 + shift * 40 * label + rng.normal(0, 40, n),
            "mean_sacc_amp": 150 - shift * 20 * label + rng.normal(0, 20, n),
        }
    )


def test_group_comparison_detects_planted_difference():
    out = compare_groups(_synthetic_subjects(n=200), ["mean_fix_dur", "mean_sacc_amp"], n_boot=200)
    row = out.set_index("feature")
    assert row.loc["mean_fix_dur", "cohens_d"] > 0.5
    assert row.loc["mean_sacc_amp", "cohens_d"] < -0.5
    assert (out.p_holm < 0.001).all()


def test_classifier_is_at_chance_without_signal_and_above_with_signal():
    feats = ["mean_fix_dur", "mean_sacc_amp"]
    auc_signal = cross_validate(_synthetic_subjects(200, 1.5), feats, n_repeats=3)["auc"].mean()
    auc_null = cross_validate(_synthetic_subjects(200, 0.0), feats, n_repeats=3)["auc"].mean()
    assert auc_signal > 0.8
    assert 0.35 < auc_null < 0.65
