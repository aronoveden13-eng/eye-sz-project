"""Score one subject's fixation file.

Usage
-----
    python scripts/predict_subject.py path/to/subject.xlsx

Needs results/subject_features.csv, which scripts/run_analysis.py creates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eyesz.predict import predict_subject  # noqa: E402


def main(path: Path, train_path: Path) -> None:
    if not train_path.is_file():
        sys.exit(f"Error: {train_path} not found. Run scripts/run_analysis.py first.")
    train = pd.read_csv(train_path, dtype={"subject": str})
    try:
        result = predict_subject(path, train)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Error: {err}")

    means = train.groupby("label")[["mean_fix_dur", "mean_sacc_amp"]].mean()
    print(f"Subject {result['subject']}: {result['n_fixations']} fixations used, "
          f"{result['n_removed']} removed")
    for name, title, unit in [
        ("mean_fix_dur", "Mean fixation duration", "ms"),
        ("mean_sacc_amp", "Mean saccade amplitude", "px"),
    ]:
        print(f"  {title}: {result[name]:.0f} {unit} "
              f"(group means: HC {means.loc[0, name]:.0f}, SZ {means.loc[1, name]:.0f})")
    print(f"  Model probability of the SZ group: {result['probability_sz']:.2f}")
    if result["was_in_training_table"]:
        print("  Note: this subject was left out of the training data before scoring.")
    if result["out_of_range"]:
        print(f"  Warning: outside the training range: {', '.join(result['out_of_range'])}")
    print("  This is a research estimate, not a diagnosis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score one subject's fixation file.")
    parser.add_argument("file", type=Path, help="fixation file (.xlsx, .xls or .csv)")
    parser.add_argument("--train", type=Path, default=ROOT / "results" / "subject_features.csv",
                        help="table of labelled subjects")
    args = parser.parse_args()
    main(args.file, args.train)
