# Eye-movement markers of schizophrenia in free viewing

Final project – *Neuroscience Data Analysis with Python*, Bar-Ilan University.

**Authors:** Adi Padness and Eden Aronov

The code was written with the help of AI (Claude).

**Question.** Zhang et al. (2024, *Schizophrenia Bulletin*) found that people at clinical
high risk who later converted to psychosis made **longer fixations** and **smaller
saccades** while freely viewing images. Do the same two markers separate people with
diagnosed schizophrenia from healthy controls in an independent, open dataset (EMS)?

**Answer (160 subjects, 80 + 80).**

| Marker | Healthy controls | Schizophrenia | Cohen's d [95% CI] | Holm p |
|---|---|---|---|---|
| Mean fixation duration (ms) | 277 ± 47 | 334 ± 90 | 0.80 [0.55, 1.05] | < .001 |
| Mean saccade amplitude (px) | 164 ± 28 | 142 ± 36 | −0.70 [−1.08, −0.36] | < .001 |

A logistic regression on these two markers alone reaches a cross-validated
**AUC of 0.78** (5-fold × 20 repeats; permutation test p < .001). On the dataset
authors' own 4-fold split it reaches 0.77. See `notebooks/final_project.ipynb`.

## Repository layout

```
src/eyesz/            analysis package
    io.py             load and clean the EMS fixation files
    features.py       per-subject features (fixation duration, saccade amplitude, ...)
    stats.py          group comparison: Welch t, Mann-Whitney, Cohen's d + bootstrap CI, Holm
    model.py          logistic regression, repeated CV, benchmark folds, permutation test
    plots.py          figures
    predict.py        score one new subject
scripts/
    run_analysis.py   full pipeline -> results/ and figures/
    build_notebook.py regenerates the notebook
    predict_subject.py  markers and model probability for one subject's file
notebooks/
    final_project.ipynb   executed notebook with explanations (Hebrew)
tests/                unit tests on hand-made data with known answers
results/              tables (csv) and summary.json
figures/              png figures
```

## How to run

1. Download the EMS dataset from the authors' repository
   (<https://github.com/YingjieSong1/EMS>, "Dataset link 2") and unzip it into `data/`,
   so that `data/EMS/Train_Valid/Fixations/` exists. The data are not included here:
   they belong to their authors and are shared under a non-commercial usage agreement,
   so each user should download them from the source.
2. Install the requirements and run:

```bash
pip install -r requirements.txt
python -m pytest tests                       # 25 tests
python scripts/run_analysis.py --data data/EMS
jupyter notebook notebooks/final_project.ipynb
```

The full pipeline takes about one minute on a laptop (most of it is the 1,000-shuffle
permutation test).

### Scoring one subject

```bash
python scripts/predict_subject.py data/EMS/Train_Valid/Fixations/001.xlsx
```

Prints the subject's two markers next to the group means, and the model's probability of
the schizophrenia group. A subject who is already in the training table is left out before
the model is fitted. The result is a research estimate, not a diagnosis.

### Problematic input

A missing folder or file, an empty or unreadable file, missing columns, or a subject with no
valid fixations stops the run with a message that says what is wrong. Non-numeric values give
a warning and those rows are dropped during cleaning.

## Method in short

* **Cleaning:** fixations outside the 1024 × 768 screen are dropped (1.8 %), as in the
  dataset authors' own code.
* **Saccades:** EMS provides fixations only, so a saccade is the jump between two
  consecutive fixations on the same image, and its amplitude is their Euclidean distance (px).
* **Statistics:** Welch's t-test and Mann-Whitney U, Cohen's d with a 5,000-sample
  bootstrap CI, Holm correction across the features.
* **Classification:** standardised logistic regression, stratified 5-fold CV repeated
  20 times (one row per subject, so no subject is ever in both train and test), and a
  1,000-shuffle permutation test of the AUC.
* **Robustness:** medians instead of means, and dropping fixations shorter than 80 ms.

## Limitations

The participants already have schizophrenia, so the analysis shows that the markers are
*associated* with the illness, not that they *predict* it before a first episode. No
medication data are available. Saccade amplitude is estimated from fixation positions and
is in pixels, not degrees. The 48 test subjects have hidden labels, so all evaluation is
cross-validated.

## References

* Zhang, D., Xu, L., Liu, X., et al. (2024). Eye movement characteristics for predicting a
  transition to psychosis: longitudinal changes and implications. *Schizophrenia Bulletin,
  51*(2), 422–431. https://doi.org/10.1093/schbul/sbae001
* Song, Y., et al. (2024). EMS: A large-scale eye movement dataset, benchmark, and new model
  for schizophrenia recognition. *IEEE Transactions on Neural Networks and Learning
  Systems*. https://doi.org/10.1109/TNNLS.2024.3441928
