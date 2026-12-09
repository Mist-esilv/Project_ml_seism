# AI Audit — "Catch & Correct" Report (6 Substantive Flaws across 3 Members)

Documented substantive flaws caught in AI-generated code or statistical reasoning, their root causes, verified fixes, and commit references.

## Flaw 1 — [Author: Vivien Gruel (Member 1)] — Collinear feature & raw ±180° longitude discontinuity
- **Location**: `src/baseline_tsunami.py` -> `add_geophysical_features()` (initial commit `5f54067`, fixed in `c8d8892`)
- **Flaw Detected**: Redundant collinear feature (`log_energy_proxy = 1.5 * Mag`), retention of raw `Latitude`/`Longitude` alongside 3D spherical coordinates, and omission of the physical ocean/land indicator.
- **Root Cause**: The initial AI-generated feature engineering function appended `geo_x`, `geo_y`, `geo_z` without dropping raw `Latitude`/`Longitude` (preserving the ±180° Pacific longitude discontinuity for distance-based models like SVM and adding multicollinearity for Logistic Regression), and computed `1.5 * Mag` which is an exact scalar multiple of `Mag`.
- **Fix Applied**: Dropped raw `Latitude` and `Longitude` after computing `(geo_x, geo_y, geo_z)`, removed the collinear `1.5 * Mag` column, added `log_depth = np.log1p(Focal Depth (km))`, and integrated `is_ocean` via `global_land_mask.globe.is_land`.
- **Verification**: Re-ran `src/baseline_tsunami.py` and `src/random_forest_tsunami.py`; Random Forest CV PR-AUC improved and feature importance confirmed `is_ocean` as the 2nd strongest predictor (18.9%), consistent with Chi-square EDA ($\chi^2 = 661.15$, 56.8% tsunami rate at sea vs 8.3% on land).

## Flaw 2 — [Author: Vivien Gruel (Member 1)] — Hardcoded 0.5 threshold, deprecated SVM API & missing dependency
- **Location**: `src/baseline_tsunami.py`, `src/random_forest_tsunami.py`, `src/svm_tsunami.py`, and `requirements.txt` (fixed in `c8d8892`)
- **Flaw Detected**:
  1. Hardcoded `0.5` classification threshold via `.predict(X_test)` despite an asymmetric early-warning cost structure (False Negatives = missed tsunamis).
  2. Deprecated `SVC(probability=True)` API in `scikit-learn 1.9.1` causing repeated `FutureWarning` spam.
  3. Missing `scikit-learn` and EDA libraries in `requirements.txt`, breaking clean-environment reproducibility.
- **Root Cause**: Default AI scaffolding uses `.predict()` at threshold `0.5`, relies on older `SVC(probability=True)` idioms, and does not sync `requirements.txt`.
- **Fix Applied**: Implemented `optimize_threshold_cv()` using out-of-fold CV probabilities (`cross_val_predict`) strictly on `X_train` to maximize F2-score; replaced `SVC(probability=True)` with `CalibratedClassifierCV(SVC(...), method="sigmoid", cv=5, ensemble=False)`; pinned all dependencies in `requirements.txt`.
- **Verification**: Re-ran all v0.1 scripts with zero warnings; CV-tuned thresholds achieved 95.9%–96.9% test Recall (3–4 missed tsunamis out of 98) with low Brier scores (`0.077`–`0.078`).

## Flaw 3 — [Author: Benoît Payet (Member 2)] — Over-claimed benefit of Focal Loss
- **Location**: `plan.md` (AI-drafted action plan) -> `src/advanced_tsunami.py` (commit `3856d1b`)
- **Flaw Detected**: The AI-generated plan recommended XGBoost + Focal Loss as "very justified for the 75/25 imbalance and the cost of false negatives", implicitly predicting a gain without planning an ablation.
- **Root Cause**: The AI transferred a result from dense object detection (Lin et al., 2017: ~1:1000 imbalance dominated by trivially easy negatives) to a moderately imbalanced (1:3) tabular problem without verifying whether the mechanism applies.
- **Fix Applied**: Added $\gamma = 0$ ($\alpha$-weighted cross-entropy) to the train-CV grid as an ablation, evaluated with identical trees and $\alpha$, added a paired bootstrap of $\Delta\text{PR-AUC}$, and updated the report recommendation to the calibrated Soft Voting ensemble instead of Focal XGBoost.
- **Verification**: Best train-CV PR-AUC per $\gamma$: `0.805` ($\gamma=0$) / `0.805` ($\gamma=1$) / `0.804` ($\gamma=2$). On the temporal test set, Focal vs $\gamma=0$ gives $\Delta\text{PR-AUC} = +0.001$, 95% CI $[-0.006, +0.010]$ (no statistically significant gain).

## Flaw 4 — [Author: Benoît Payet (Member 2)] — Overfitting of v0.1 tree models never measured
- **Location**: `src/random_forest_tsunami.py`, `src/baseline_tsunami.py::evaluate_baseline` -> fixed in `src/step3_utils.py` (commit `3856d1b`)
- **Flaw Detected**: The v0.1 evaluation printed only CV and test scores, never the in-sample training score, making an overfitting/underfitting diagnosis impossible. The tuned Random Forest (`max_depth=10`, `min_samples_leaf=1`) strongly memorizes the training set.
- **Root Cause**: The AI optimized for CV PR-AUC and treated strong CV scores as absence of overfitting, skipping the train-vs-validation gap check.
- **Fix Applied**: `src/step3_utils.py::evaluate_model` reports in-sample train PR-AUC, OOF CV PR-AUC, and their gap for every model, explicitly analyzed in the report.
- **Verification**: Overfitting gap measured in `report/results/ensemble_results.csv`: Random Forest `+0.212` (train `0.995` vs CV `0.783`), HistGradientBoosting `+0.185`, Logistic Regression `+0.005`, Focal XGBoost (depth 3, subsampling) `+0.111`.

## Flaw 5 — [Author: Maximilien Studer (Member 3)] — Post-event leakage risk in `MMI Int` regression
- **Location**: `src/mmi_regression.py` (initial draft -> fixed in commit `76272ad` and refactored into `src/mmi_regression.py`)
- **Flaw Detected**: Including post-event impact variables (`Deaths`, `Damage ($Mil)`, `Houses Destroyed`) as predictors of `MMI Int` would cause severe target leakage because these quantities are only observed after the earthquake alongside field intensity surveys.
- **Root Cause**: Unconstrained regression scaffolding tends to ingest all numeric columns of a CSV without enforcing operational time-of-prediction boundaries.
- **Fix Applied**: Explicitly whitelisted only immediate source parameters (`FEATURES = ["Latitude", "Longitude", "Focal Depth (km)", "Mag"]`) and dropped all post-event columns before splitting.
- **Verification**: Verified in `src/mmi_regression.py` that only the 4 immediate features enter `X_train` and `X_test`.

## Flaw 6 — [Author: Maximilien Studer (Member 3)] — Random-CV overstating temporal & spatial skill on `MMI Int` + missing formal heteroscedasticity check
- **Location**: `src/mmi_regression.py` (commit `76272ad` -> finalized on `main`)
- **Flaw Detected**:
  1. Initial random k-fold CV suggested modest predictive skill ($R^2 \approx 0.17$–$0.18$), masking a severe post-2012 temporal target shift (train mean `7.29` vs test mean `5.78`) and geographic covariate shift.
  2. Residual heteroscedasticity was initially checked only via raw Pearson correlation without a formal statistical test p-value.
- **Root Cause**: Standard random CV violates temporal and spatial independence, and basic AI residual plots omit formal hypothesis tests.
- **Fix Applied**: Enforced chronological evaluation (`Year < 2012` vs `>= 2012`), added KMeans spatial `GroupKFold` ($k \in \{5, 8, 12\}$), added a formal Spearman rank test (`scipy.stats.spearmanr`) on `|residuals|` vs predictions in `residual_checks()`, and explicitly concluded in the report that `MMI Int` models are a feasibility diagnostic and NOT deployable.
- **Verification**: Temporal test $R^2$ is negative for all models (`-0.712` Dummy, `-0.377` Ridge, `-0.431` RF, `-0.394` GB) and spatial `GroupKFold` $R^2$ drops near zero (max `0.083`), saved in `report/results/mmi_*.csv` and `report/figures/residuals_*.png`.
