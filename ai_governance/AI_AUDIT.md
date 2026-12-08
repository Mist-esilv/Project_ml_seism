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

## Flaw 3 — [Author: Member 2 (TBD)]
- **Location**: *(To be completed by Member 2 — e.g., `src/ensemble_tsunami.py` or `src/advanced_tsunami.py`)*
- **Flaw Detected**:
- **Root Cause**:
- **Fix Applied**:
- **Verification**:

## Flaw 4 — [Author: Member 3 (TBD)]
- **Location**: *(To be completed by Member 3 — e.g., `src/mmi_regression.py`)*
- **Flaw Detected**:
- **Root Cause**:
- **Fix Applied**:
- **Verification**:
