"""Tests for scoring one new subject."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyesz.predict import predict_subject  # noqa: E402


@pytest.fixture
def train():
    """20 HC with short fixations and large saccades, 20 SZ with the opposite."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "subject": [f"{i:03d}" for i in [*range(20), *range(200, 220)]],
            "label": [0] * 20 + [1] * 20,
            "mean_fix_dur": np.r_[rng.normal(250, 20, 20), rng.normal(350, 20, 20)],
            "mean_sacc_amp": np.r_[rng.normal(180, 15, 20), rng.normal(120, 15, 20)],
        }
    )


def _write(path, duration, step, n=4):
    pd.DataFrame(
        {
            "IMAGE": "a.jpg", "FIX_INDEX": range(1, n + 1), "FIX_DURATION": duration,
            "FIX_X": [100 + step * i for i in range(n)], "FIX_Y": 300,
        }
    ).to_csv(path, index=False)
    return path


def test_markers_and_direction(tmp_path, train):
    hc = predict_subject(_write(tmp_path / "900.csv", 250, 180), train)
    sz = predict_subject(_write(tmp_path / "901.csv", 350, 120), train)
    assert (hc["mean_fix_dur"], hc["mean_sacc_amp"]) == (250, 180)
    assert hc["probability_sz"] < 0.5 < sz["probability_sz"]


def test_known_subject_is_left_out_of_training(tmp_path, train):
    path = _write(tmp_path / "005.csv", 250, 180)
    result = predict_subject(path, train)
    without = predict_subject(path, train[train.subject != "005"])
    assert result["was_in_training_table"] and not without["was_in_training_table"]
    assert result["probability_sz"] == pytest.approx(without["probability_sz"])


def test_values_outside_training_range_are_reported(tmp_path, train):
    result = predict_subject(_write(tmp_path / "902.csv", 2000, 180), train)
    assert result["out_of_range"] == ["mean_fix_dur"]


def test_one_fixation_is_not_enough(tmp_path, train):
    with pytest.raises(ValueError, match="At least two"):
        predict_subject(_write(tmp_path / "903.csv", 250, 180, n=1), train)
