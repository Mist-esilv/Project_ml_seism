# AI Audit — "Catch & Correct" Report (≥ 4 Substantive Flaws, min. 1 per student)

Document at least 4 concrete flaws caught in AI-generated code or statistical reasoning, their root cause, and the verified fix.

## Flaw 1 — [Author: Vivien (Member 1)]
- **Location**: `src/baseline_tsunami.py` -> `add_geophysical_features()` (initial commit `5f54067`, fixed in `c8d8892`)
- **Flaw Detected**: Redundant collinear feature (`log_energy_proxy = 1.5 * Mag`), retention of raw `Latitude`/`Longitude` alongside 3D spherical coordinates, and omission of the physical ocean/land indicator.
- **Root Cause**: The initial AI-generated feature engineering function appended `geo_x`, `geo_y`, `geo_z` without dropping raw `Latitude`/`Longitude` (preserving the ±180° Pacific longitude discontinuity for distance-based models like SVM and adding multicollinearity for Logistic Regression), and computed `1.5 * Mag` which is an exact scalar multiple of `Mag`.
- **Fix Applied**: Dropped raw `Latitude` and `Longitude` after computing `(geo_x, geo_y, geo_z)`, removed the collinear `1.5 * Mag` column, added `log_depth = np.log1p(Focal Depth (km))`, and integrated `is_ocean` via `global_land_mask.globe.is_land`.
- **Verification**: Re-ran `src/baseline_tsunami.py` and `src/random_forest_tsunami.py`; Random Forest CV PR-AUC improved and feature importance confirmed `is_ocean` as the 2nd strongest predictor (18.9%), consistent with Chi-square EDA ($\chi^2 = 661.15$, 56.8% tsunami rate at sea vs 8.3% on land).

## Flaw 2 — [Author: Vivien (Member 1)]
- **Location**: `src/baseline_tsunami.py`, `src/random_forest_tsunami.py`, `src/svm_tsunami.py`, and `requirements.txt` (fixed in `c8d8892`)
- **Flaw Detected**: Three linked engineering/evaluation flaws:
  1. Hardcoded `0.5` classification threshold via `.predict(X_test)` despite an asymmetric early-warning cost structure (False Negatives = missed tsunamis).
  2. Deprecated `SVC(probability=True)` API in `scikit-learn 1.9.1` causing repeated `FutureWarning` spam and unverified probability calibration.
  3. Missing `scikit-learn` (and EDA libraries) in `requirements.txt`, which would break clean-environment reproducibility.
- **Root Cause**: Default AI scaffolding uses `.predict()` at threshold `0.5`, relies on older `SVC(probability=True)` idioms, and does not automatically sync `requirements.txt` after adding imports.
- **Fix Applied**:
  1. Implemented `optimize_threshold_cv()` using out-of-fold CV probabilities (`cross_val_predict`) strictly on `X_train` to maximize F2-score without touching `X_test`.
  2. Replaced `SVC(probability=True)` with `CalibratedClassifierCV(SVC(...), method="sigmoid", cv=5, ensemble=False)`.
  3. Froze all installed environment dependencies into `requirements.txt`.
- **Verification**: Re-ran `src/baseline_tsunami.py`, `src/random_forest_tsunami.py`, and `src/svm_tsunami.py` with zero warnings; CV-tuned thresholds (`0.35` LogReg, `0.23` RF, `0.10` SVM) achieved 95.9%–96.9% test Recall (only 3–4 missed tsunamis out of 98) while keeping Brier scores low (`0.077`–`0.078`).

## Flaw 3 — [Author: Benoit (Member 2)] — Over-claimed benefit of Focal Loss
- **Location**: `plan.md` (AI-drafted action plan, Member 2 section) → `src/advanced_tsunami.py`
- **Flaw Detected**: The AI-generated plan recommended XGBoost + Focal Loss as "very justified for the 75/25 imbalance and the cost of false negatives", implicitly predicting a gain. No ablation was planned, so any improvement would have been credited to Focal Loss without proof.
- **Root Cause**: The AI transferred a result from dense object detection (Lin et al., 2017: about 1:1000 imbalance dominated by trivially easy negatives) to a moderately imbalanced (1:3) tabular problem, without checking that the mechanism applies.
- **Fix Applied**: Added γ = 0 (α-weighted cross-entropy) to the train-CV grid as an ablation. Evaluated the γ = 0 model with the same trees and α. Added a paired bootstrap of the PR-AUC difference. Rewrote the report conclusion: the recommended model is now the calibrated soft-voting ensemble, not the focal model.
- **Verification**: Best train-CV PR-AUC per γ: 0.805 (γ=0) / 0.805 (γ=1) / 0.804 (γ=2). On the test set, focal vs. γ=0: ΔPR-AUC = +0.001, 95 % CI [−0.006, +0.010], so no significant gain. Focal loss only moves the trade-off (52 vs. 60 false alarms, but 8 vs. 6 missed tsunamis).
- **Version update**: commit `<hash to fill after commit>` (`src/advanced_tsunami.py`, `report/sections/step3_member2.tex`)

## Flaw 4 — [Author: Benoit (Member 2)] — Overfitting of v0.1 tree models never measured
- **Location**: `src/random_forest_tsunami.py`, `src/baseline_tsunami.py::evaluate_baseline` (AI-generated v0.1 scripts)
- **Flaw Detected**: The v0.1 evaluation printed only CV and test scores, never the in-sample training score, so the overfitting / underfitting diagnosis required by the guidelines was impossible. The tuned Random Forest (`max_depth=10`, `min_samples_leaf=1`) memorises the training set.
- **Root Cause**: The AI optimised for the reported metric (CV PR-AUC) and treated "good CV" as "no overfitting problem", skipping the train-vs-validation gap.
- **Fix Applied**: The Step 3 protocol (`src/step3_utils.py::evaluate_model`) reports the train PR-AUC, the OOF CV PR-AUC and their gap for every model. The report discusses it in "Limitations of version 0.1".
- **Verification**: Gap: Random Forest +0.212 (train 0.995 vs. CV 0.783), HistGradientBoosting +0.185, logistic regression +0.005, focal XGBoost (depth 3, subsampling) +0.111. See `report/results/ensemble_results.csv`.
- **Version update**: commit `<hash to fill after commit>` (`src/step3_utils.py`)

## Flaw 5 — [Author: Member 3 (TBD)]
- **Location**: *(To be completed by Member 3 — e.g., `src/mmi_regression.py`)*
- **Flaw Detected**:
- **Root Cause**:
- **Fix Applied**:
- **Verification**:
