"""Loading the EMS fixation data.

The EMS dataset (Song et al., 2024, IEEE TNNLS) stores one Excel file per subject.
Each row is one fixation, with the columns:

    IMAGE         name of the image being viewed (100 images in total)
    FIX_INDEX     running index of the fixation within the trial
    FIX_DURATION  fixation duration in ms
    FIX_X, FIX_Y  fixation position on the screen in pixels (screen = 1024 x 768)

Labelled subjects are in ``Train_Valid/Fixations``. Following the dataset authors'
own data loader, subject ids below 200 are healthy controls (HC, label 0) and ids
of 200 and above are people with schizophrenia (SZ, label 1). The ``Test`` folder
has hidden labels (the authors score it by e-mail), so it is not used here.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

SCREEN_W = 1024
SCREEN_H = 768
REQUIRED_COLUMNS = ["IMAGE", "FIX_INDEX", "FIX_DURATION", "FIX_X", "FIX_Y"]
NUMERIC_COLUMNS = ["FIX_INDEX", "FIX_DURATION", "FIX_X", "FIX_Y"]


def label_from_subject_id(subject_id: str | int) -> int:
    """Return 1 for schizophrenia (id >= 200) and 0 for healthy control (id < 200)."""
    try:
        return int(int(subject_id) >= 200)
    except ValueError:
        raise ValueError(
            f"Subject id {subject_id!r} is not a number, so its group is unknown"
        ) from None


def find_fixation_files(dataset_dir: str | Path, split: str = "Train_Valid") -> list[Path]:
    """List the per-subject fixation files of one split, sorted by subject id."""
    folder = Path(dataset_dir) / split / "Fixations"
    if not folder.is_dir():
        raise FileNotFoundError(f"No fixation folder at {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.suffix.lower() in {".xlsx", ".xls", ".csv"}
        and not p.name.startswith("~$")  # temporary file Excel makes while a file is open
    ]
    if not files:
        raise FileNotFoundError(f"No .xlsx, .xls or .csv files in {folder}")
    return sorted(files, key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)


def read_subject_file(path: str | Path) -> pd.DataFrame:
    """Read one subject's fixations and keep only the columns we need.

    Raises ``FileNotFoundError`` if the file does not exist and ``ValueError`` if it
    cannot be read, lacks a required column or has no rows. Cells that should be
    numbers but are not become missing values, with a warning; ``clean_fixations``
    then drops those rows.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    try:
        df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    except Exception as err:
        raise ValueError(f"{path.name}: could not read the file ({err})") from err
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if df.empty:
        raise ValueError(f"{path.name}: the file has no fixations")
    df = df[REQUIRED_COLUMNS].copy()
    for col in NUMERIC_COLUMNS:
        numbers = pd.to_numeric(df[col], errors="coerce")
        n_bad = int((numbers.isna() & df[col].notna()).sum())
        if n_bad:
            warnings.warn(f"{path.name}: {n_bad} non-numeric value(s) in {col}", stacklevel=2)
        df[col] = numbers
    df.insert(0, "subject", path.stem)
    return df


def load_fixations(dataset_dir: str | Path, split: str = "Train_Valid") -> pd.DataFrame:
    """Load all subjects of a split into one long table (one row per fixation).

    Adds a ``label`` column (0 = HC, 1 = SZ) based on the subject id.
    """
    frames = [read_subject_file(p) for p in find_fixation_files(dataset_dir, split)]
    data = pd.concat(frames, ignore_index=True)
    data["label"] = data["subject"].map(label_from_subject_id)
    return data


def load_benchmark_folds(dataset_dir: str | Path) -> dict[str, int]:
    """Subject -> fold (0-3) from ``Train_Valid.xlsx``, the 4-fold split the EMS
    authors used for their published benchmark."""
    sheet = pd.read_excel(Path(dataset_dir) / "Train_Valid.xlsx", dtype=str)
    folds = {}
    for k, col in enumerate(sheet.columns):
        for s in sheet[col].dropna():
            folds[str(s).strip().zfill(3)] = k
    return folds


def clean_fixations(
    data: pd.DataFrame,
    min_duration_ms: float = 0.0,
    screen_w: int = SCREEN_W,
    screen_h: int = SCREEN_H,
) -> pd.DataFrame:
    """Drop fixations that fall off the screen (as the dataset authors do) and,
    optionally, very short fixations.

    Returns a new table sorted by subject, image and fixation index. Raises
    ``ValueError`` if no fixation is left.
    """
    on_screen = (
        data["FIX_X"].between(0, screen_w, inclusive="left")
        & data["FIX_Y"].between(0, screen_h, inclusive="left")
    )
    keep = on_screen & data["FIX_DURATION"].notna() & (data["FIX_DURATION"] >= min_duration_ms)
    if not keep.any():
        raise ValueError("No valid fixations left after cleaning; check the input values")
    out = data.loc[keep].copy()
    return out.sort_values(["subject", "IMAGE", "FIX_INDEX"]).reset_index(drop=True)
