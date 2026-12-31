"""Builds notebooks/final_project.ipynb (run it afterwards with nbconvert --execute)."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# זיהוי סכיזופרניה לפי תנועות עיניים בצפייה חופשית
### Final Project – Neuroscience Data Analysis with Python

**שאלת המחקר:** האם סמני תנועות העיניים שניבאו מעבר לפסיכוזה אצל אנשים בסיכון גבוה (fixations ארוכות וסקאדות קטנות; Zhang et al., 2024) מבחינים גם בין אנשים עם סכיזופרניה לבין אנשים בריאים, במשימת צפייה חופשית בתמונות?

**דאטה:** EMS dataset (Song et al., 2024) – 160 נבדקים עם תוויות (80 בריאים, 80 עם סכיזופרניה), כל אחד צפה ב-100 תמונות.

**מבנה ה-notebook:**
1. טעינה ובקרת איכות
2. חישוב הסמנים לכל נבדק
3. השוואה בין הקבוצות
4. סיווג ברמת הנבדק (logistic regression + cross-validation)
5. בדיקות robustness
6. סיכום ומגבלות

כל הקוד נמצא בחבילה `src/eyesz`, וה-notebook רק מפעיל אותה ומסביר את התוצאות."""),
    code("""import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from eyesz import plots
from eyesz.io import load_fixations, clean_fixations, load_benchmark_folds
from eyesz.features import subject_features, PRIMARY_FEATURES, ALL_FEATURES
from eyesz.stats import compare_groups
from eyesz.model import (cross_validate, cross_validate_predefined, summarise_cv,
                         out_of_fold_probabilities, roc_points, permutation_test_auc,
                         fitted_coefficients)

# Where the unzipped EMS folder is (the folder that holds Train_Valid/).
DATA_DIR = ROOT / "data" / "EMS"
pd.set_option("display.precision", 3)
%matplotlib inline"""),
    md("""## 1. טעינה ובקרת איכות

לכל נבדק יש קובץ Excel, ובו שורה לכל fixation: התמונה, מספר ה-fixation, המשך שלה (ms) והמיקום על המסך (px, מסך של 1024×768).
התווית נקבעת לפי מספר הנבדק, כמו שכתוב ב-README של הדאטה: מספר קטן מ-200 הוא בריא (0), ו-200 ומעלה הוא סכיזופרניה (1).

**ניקוי:** מוחקים fixations שנפלו מחוץ למסך, כמו שעשו כותבי הדאטה בקוד שלהם."""),
    code("""raw = load_fixations(DATA_DIR)
fix = clean_fixations(raw)

per_subject = raw.groupby("subject").label.first()
print(f"Subjects: {raw.subject.nunique()}  (HC = {(per_subject == 0).sum()}, SZ = {(per_subject == 1).sum()})")
print(f"Images: {raw.IMAGE.nunique()}")
print(f"Fixations: {len(raw):,} raw -> {len(fix):,} after removing off-screen ({100*(1-len(fix)/len(raw)):.1f}% removed)")
fix.head()"""),
    md("""**דוגמה:** מסלול המבט (scan path) של נבדק בריא ושל נבדק עם סכיזופרניה על אותה תמונה. גודל הנקודה מייצג את משך ה-fixation.
בחרנו את הנבדק הכי "טיפוסי" בכל קבוצה, כלומר הקרוב ביותר לחציון של הקבוצה בשני הסמנים, כדי שהדוגמה לא תהיה נבחרת באופן מוטה."""),
    code("""feats = subject_features(fix)

z = (feats[PRIMARY_FEATURES] - feats[PRIMARY_FEATURES].mean()) / feats[PRIMARY_FEATURES].std()
example = {}
for g in (0, 1):
    zg = z[feats.label == g]
    example[g] = feats.loc[(zg - zg.median()).pow(2).sum(axis=1).idxmin(), "subject"]
image = fix.IMAGE.value_counts().index[0]
plots.fig_scanpaths(fix, image, example);"""),
    md("""## 2. הסמנים לכל נבדק

הדאטה כבר מחולק ל-fixations, ולכן **סקאדה** מוגדרת כקפיצה בין שתי fixations עוקבות על אותה תמונה. **גודל הסקאדה** הוא המרחק האוקלידי ביניהן בפיקסלים. לא סופרים קפיצה בין תמונות.

| Feature | הגדרה | סוג |
|---|---|---|
| `mean_fix_dur` | משך fixation ממוצע (ms) | ראשי (מהמאמר) |
| `mean_sacc_amp` | גודל סקאדה ממוצע (px) | ראשי (מהמאמר) |
| `n_fix_per_img` | מספר fixations ממוצע לתמונה | משני |
| `scanpath_len` | אורך מסלול המבט הכולל לתמונה (px) | משני |"""),
    code("""feats[["subject", "label"] + ALL_FEATURES].groupby("label")[ALL_FEATURES].describe().T.round(1)"""),
    md("""## 3. השוואה בין הקבוצות

לכל feature מחשבים:
- **Welch's t-test**, שלא מניח שוויון שונויות. זה חשוב כאן, כי השונות בקבוצת הסכיזופרניה גדולה יותר.
- **Mann-Whitney U**, למקרה שההתפלגות לא נורמלית.
- **Cohen's d** (SZ פחות HC), עם רווח סמך של 95% ב-bootstrap.
- **תיקון Holm** להשוואות מרובות.

**ההשערה מהמאמר:** d חיובי למשך ה-fixation ו-d שלילי לגודל הסקאדה."""),
    code("""comp = compare_groups(feats, ALL_FEATURES)
comp[["feature", "HC_mean", "SZ_mean", "t", "p_welch", "p_mannwhitney", "p_holm", "cohens_d", "d_ci_low", "d_ci_high"]]"""),
    code("""plots.fig_primary_features(feats, comp);"""),
    code("""plots.fig_effect_sizes(comp);"""),
    md("""**פרשנות:** שני הסמנים הראשיים יוצאים בכיוון שחזה המאמר. לאנשים עם סכיזופרניה יש fixations ארוכות יותר וסקאדות קצרות יותר, בגודל אפקט בינוני-גדול. גם שני הסמנים המשניים מראים חיפוש ויזואלי מצומצם יותר: פחות fixations לתמונה ומסלול מבט קצר יותר.

**שימו לב:** הסמנים לא בלתי תלויים זה בזה. זמן הצפייה בכל תמונה קבוע, ולכן fixations ארוכות יותר פירושן בהכרח פחות fixations:"""),
    code("""feats[ALL_FEATURES].corr().round(2)"""),
    md("""## 4. סיווג ברמת הנבדק

**המודל:** logistic regression עם standardization. ה-scaler מותאם רק על נתוני ה-train בכל fold.

**הערכה:** stratified 5-fold cross-validation, שחוזר 20 פעמים עם חלוקות שונות. יש שורה אחת לכל נבדק, ולכן נבדק נמצא תמיד כולו ב-train או כולו ב-test, כך שאין data leakage.

**Baseline:** הקבוצות שוות בגודלן, ולכן ניחוש אקראי נותן accuracy של 50% ו-AUC של 0.5."""),
    code("""FEATURE_SETS = {
    "Primary (2 markers)": PRIMARY_FEATURES,
    "Fixation duration only": ["mean_fix_dur"],
    "Saccade amplitude only": ["mean_sacc_amp"],
    "All 4 features": ALL_FEATURES,
}
cv_table = pd.DataFrame({name: summarise_cv(cross_validate(feats, fs)) for name, fs in FEATURE_SETS.items()}).T
cv_table[["auc_mean", "auc_sd", "accuracy_mean", "sensitivity_mean", "specificity_mean"]]"""),
    code("""y = feats.label.to_numpy()
curves = {k: roc_points(y, out_of_fold_probabilities(feats, FEATURE_SETS[k]))
          for k in ["Primary (2 markers)", "All 4 features"]}
plots.fig_roc(curves);"""),
    md("""**האם ה-AUC טוב יותר ממקרי?** כדי לבדוק, עושים permutation test: מערבבים את התוויות 1000 פעמים ובכל פעם מריצים מחדש את כל ה-cross-validation. כך מקבלים את ההתפלגות של ה-AUC כשאין שום קשר אמיתי בין הסמנים לאבחנה."""),
    code("""perm = permutation_test_auc(feats, PRIMARY_FEATURES, n_permutations=1000)
print(f"Observed AUC = {perm['observed_auc']:.3f};  null mean = {perm['null'].mean():.3f};  "
      f"null 95th percentile = {np.percentile(perm['null'], 95):.3f};  p = {perm['p_value']:.4f}")
plots.fig_permutation(perm);"""),
    md("""**משקלות המודל** (standardized, מותאם על כל הנבדקים, לצורך פרשנות בלבד): משקל חיובי פירושו שערך גבוה יותר מעלה את ההסתברות לסכיזופרניה."""),
    code("""fitted_coefficients(feats, PRIMARY_FEATURES).round(2)"""),
    md("""### השוואה ל-benchmark של EMS

כותבי הדאטה פרסמו benchmark על חלוקה קבועה של 4 folds (`Train_Valid.xlsx`). כדי שההשוואה תהיה הוגנת, מריצים את אותו מודל פשוט בדיוק על החלוקה הזו. אפשר להשוות את התוצאה ל-validation AUC שדווח ב-README של הכותבים: בין 0.72 ל-0.90, כאשר MSNet, מודל deep learning, הגיע ל-0.897."""),
    code("""bench_folds = load_benchmark_folds(DATA_DIR)
bench = pd.DataFrame({name: summarise_cv(cross_validate_predefined(feats, fs, bench_folds))
                      for name, fs in FEATURE_SETS.items()}).T
bench[["auc_mean", "auc_sd", "accuracy_mean", "sensitivity_mean", "specificity_mean"]]"""),
    md("""## 5. בדיקות robustness

האם התוצאה תלויה בבחירות שעשינו? בודקים שתי אפשרויות חלופיות:
1. **מדיאנה במקום ממוצע.** ההתפלגות של משכי ה-fixations מוטה ימינה, וממוצע רגיש לערכים קיצוניים.
2. **השמטת fixations קצרות מ-80ms.** fixations קצרות מאוד עלולות להיות רעש של מכשיר המדידה."""),
    code("""med = feats.rename(columns={"median_fix_dur": "med_fix", "median_sacc_amp": "med_amp"})
feats80 = subject_features(clean_fixations(raw, min_duration_ms=80))

robust = pd.concat({
    "Main analysis (means)": compare_groups(feats, PRIMARY_FEATURES),
    "Medians": compare_groups(med, ["med_fix", "med_amp"]),
    "Drop fixations < 80 ms": compare_groups(feats80, PRIMARY_FEATURES),
})[["feature", "cohens_d", "d_ci_low", "d_ci_high", "p_holm"]]
robust["CV AUC"] = [
    cv_table.loc["Primary (2 markers)", "auc_mean"]] * 2 + [
    summarise_cv(cross_validate(med, ["med_fix", "med_amp"]))["auc_mean"]] * 2 + [
    summarise_cv(cross_validate(feats80, PRIMARY_FEATURES))["auc_mean"]] * 2
robust"""),
    md("""## 6. סיכום ומגבלות

**ממצאים:**
- שני הסמנים מ-Zhang et al. (2024) מופיעים גם אצל אנשים עם סכיזופרניה מאובחנת, באותו כיוון ובגודל אפקט בינוני-גדול.
- מודל פשוט עם שני משתנים בלבד מבחין בין הקבוצות טוב בהרבה ממקרי (permutation p < .001). עם זאת, הוא נמוך יותר ממודלי ה-deep learning שבתוך ה-benchmark.
- התוצאה יציבה גם עם מדיאנות וגם בלי fixations קצרות.

**מגבלות:**
- **הנבדקים כבר חולים.** אפשר להסיק מכאן שהסמנים *קשורים* לסכיזופרניה, אבל לא שהם *מנבאים* אותה לפני ההתקף הראשון.
- **תרופות.** אין לנו מידע על טיפול תרופתי, ותרופות אנטי-פסיכוטיות יכולות להשפיע בעצמן על תנועות העיניים.
- **סקאדות משוערות.** הדאטה מכיל רק fixations, אז סקאדה היא המרחק בין fixations ולא מדידה ישירה. בנוסף היא בפיקסלים ולא במעלות זווית ראייה.
- **משימה שונה.** יש הבדלים בתמונות, בזמני הצפייה ובאוכלוסייה בין EMS לבין המאמר, ולכן משווים את כיוון האפקט ולא את הערכים עצמם.
- **אין test set חיצוני.** התוויות של 48 נבדקי ה-test מוסתרות, ולכן כל ההערכה מבוססת על cross-validation."""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "final_project.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
