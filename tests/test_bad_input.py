"""Tests for missing, broken or partly wrong input files."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyesz.io import (  # noqa: E402
    clean_fixations,
    find_fixation_files,
    label_from_subject_id,
    load_fixations,
    read_subject_file,
)

HEADER = "IMAGE,FIX_INDEX,FIX_DURATION,FIX_X,FIX_Y\n"


@pytest.fixture
def folder(tmp_path):
    """An empty dataset folder with the same structure as EMS."""
    path = tmp_path / "Train_Valid" / "Fixations"
    path.mkdir(parents=True)
    return path


def test_valid_files_load_without_warnings(folder, tmp_path, recwarn):
    (folder / "001.csv").write_text(HEADER + "a.jpg,1,200,10,20\n")
    (folder / "201.csv").write_text(HEADER + "a.jpg,1,300,30,40\n")
    data = load_fixations(tmp_path)
    assert data["subject"].tolist() == ["001", "201"]
    assert data["label"].tolist() == [0, 1]
    assert len(recwarn) == 0


def test_folder_without_files(folder, tmp_path):
    with pytest.raises(FileNotFoundError, match="No .xlsx"):
        find_fixation_files(tmp_path)


def test_excel_temporary_file_is_skipped(folder, tmp_path):
    (folder / "001.csv").write_text(HEADER + "a.jpg,1,200,10,20\n")
    (folder / "~$001.xlsx").write_text("temporary")
    assert [p.name for p in find_fixation_files(tmp_path)] == ["001.csv"]


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_subject_file(tmp_path / "999.xlsx")


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("001.csv", "", "could not read"),
        ("001.xlsx", "this is not an Excel file", "could not read"),
        ("001.csv", HEADER, "no fixations"),
        ("001.csv", "IMAGE,FIX_INDEX\na.jpg,1\n", "missing columns"),
    ],
)
def test_broken_file_gives_a_clear_error(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_subject_file(path)


def test_non_numeric_value_warns_and_row_is_dropped(tmp_path):
    path = tmp_path / "001.csv"
    path.write_text(HEADER + "a.jpg,1,200,10,20\na.jpg,2,oops,30,40\n")
    with pytest.warns(UserWarning, match="1 non-numeric"):
        data = read_subject_file(path)
    assert clean_fixations(data)["FIX_DURATION"].tolist() == [200]


def test_nothing_left_after_cleaning():
    data = pd.DataFrame(
        {
            "subject": ["001"], "IMAGE": ["a.jpg"], "FIX_INDEX": [1],
            "FIX_DURATION": [200], "FIX_X": [5000], "FIX_Y": [5000],
        }
    )
    with pytest.raises(ValueError, match="No valid fixations"):
        clean_fixations(data)


def test_subject_id_must_be_a_number():
    with pytest.raises(ValueError, match="not a number"):
        label_from_subject_id("abc")
