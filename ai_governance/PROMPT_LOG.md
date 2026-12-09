# AI Prompt Log — Group Studer / Gruel / Payet (5 High-Stakes Interactions)

Documented high-stakes prompts across all 3 members showing schema constraints, leakage boundaries, statistical assumptions, and verification steps.

## Entry 1 — [Author: Vivien Gruel (Member 1)]
- **Stage**: Problem Formulation, Leakage Boundaries & Validation Protocol
- **Goal**: Define a leak-free temporal validation setup and appropriate statistical tests for the real-time tsunami early-warning task (`Tsu` binary target on `Data/earthquakes_filtered.csv`).
- **Exact Prompt (with guardrails)**:
  > Using `Data/earthquakes_filtered.csv` (2,344 rows, 1950–2020), design the EDA statistical tests and baseline validation pipeline for binary target `y = df["Tsu"].notna().astype(int)` (24.8% positive).
  > Constraints:
  > 1. Allowed input features ONLY: `Latitude`, `Longitude`, `Focal Depth (km)`, `Mag` (known within 2 minutes of the quake). Strictly exclude post-event columns (`MMI Int`, `Deaths`, `Injuries`, `Damage*`, `Houses*`, `Total*`) to prevent target leakage.
  > 2. Use a chronological train/test split (`Year < 2012` vs `Year >= 2012`) instead of a random split to prevent temporal leakage.
  > 3. Before comparing `Mag` and `Focal Depth (km)` across tsunami classes, test normality with Shapiro-Wilk and automatically fall back to non-parametric Mann-Whitney U if normality is rejected; test ocean/land association with Chi-square.
  > 4. Wrap all preprocessing (`SimpleImputer`, `StandardScaler`) inside a `scikit-learn` `Pipeline` fitted strictly inside 5-fold `StratifiedKFold` CV on `X_train`. Evaluate using PR-AUC, F2-score, Recall, and Brier score (not accuracy).
- **Constraints Specified**:
  - Strict pre-event schema (`Latitude`, `Longitude`, `Focal Depth (km)`, `Mag`).
  - Chronological split (`SPLIT_YEAR = 2012`) and inside-CV `Pipeline`.
  - Normality check (Shapiro-Wilk) + non-parametric fallback (Mann-Whitney U, $\chi^2$).
  - Imbalance-aware and cost-sensitive metrics (PR-AUC, F2, Recall, Brier).
- **Verification**:
  - Verified Shapiro-Wilk rejects normality ($p < 10^{-7}$ for `Mag`, $p < 10^{-36}$ for `Focal Depth (km)`), confirming Mann-Whitney U ($p = 2.25 \times 10^{-128}$ and $p = 1.59 \times 10^{-11}$) and Chi-square for `is_ocean` ($\chi^2 = 661.15$, $p = 8.42 \times 10^{-146}$) in `src/eda_tsunami.py`.
  - Verified zero post-event features enter `X_train` in `src/baseline_tsunami.py`.

## Entry 2 — [Author: Vivien Gruel (Member 1)]
- **Stage**: Feature Engineering, Threshold Optimization & AutoML v0.1 Comparison
- **Goal**: Build a leak-free v0.1 model comparison (`Dummy`, `LogisticRegression`, `RandomForest`, calibrated `SVM RBF`, `HistGradientBoosting`) with CV-only threshold tuning and 95% bootstrap confidence intervals.
- **Exact Prompt (with guardrails)**:
  > Extend `src/baseline_tsunami.py` and create `src/compare_models.py` comparing Dummy, LogisticRegression, tuned RandomForest, calibrated RBF SVM, and tuned HistGradientBoosting.
  > Constraints:
  > 1. Replace raw `Latitude`/`Longitude` with 3D unit-sphere coordinates (`geo_x`, `geo_y`, `geo_z`) to avoid the ±180° Pacific discontinuity, drop strictly collinear linear transforms of `Mag`, and add an ocean indicator (`is_ocean` via `global_land_mask`).
  > 2. Tune hyperparameters via `GridSearchCV` (scoring=`average_precision`) and optimize the F2 decision threshold strictly using out-of-fold CV probabilities (`cross_val_predict`) on `X_train` — never tune thresholds or hyperparameters on `X_test`.
  > 3. Report 95% percentile bootstrap confidence intervals (1,000 resamples) on `X_test` for PR-AUC, F2, and Recall, plus comparative PR, ROC, and calibration curves in `report/figures/`.
- **Constraints Specified**:
  - No collinearity / no ±180° wrap-around discontinuity.
  - Strictly train-only hyperparameter search and out-of-fold CV threshold tuning.
  - Uncertainty quantification via 95% bootstrap CIs and probability calibration diagrams.
- **Verification**:
  - Executed `src/compare_models.py` in `.venv` with zero deprecation warnings; verified `is_ocean` is the #2 most important feature (18.9% in RF) and checked all generated plots and `report/v01_model_comparison.csv`.

## Entry 3 — [Author: Benoît Payet (Member 2)]
- **Stage**: Step 3 — Ensembles (v0.2), Out-of-Course Focal-Loss XGBoost (v0.3), and TreeSHAP Explainability
- **Tool**: Claude Code (Claude Opus), agentic mode with repository access
- **Goal**: Implement `src/step3_utils.py`, `src/ensemble_tsunami.py`, `src/advanced_tsunami.py`, `src/explainability_tsunami.py`, and the Step 3 report section.
- **Iteration 1 (Bare prompt, verbatim)**:
  > fait ma partie et ce qui n'est pas encore dans le plan.md
  - *Risk identified*: No metric, split, or leakage boundary was explicitly stated in the bare prompt; constraints came only implicitly from `plan.md` and `src/baseline_tsunami.py`.
- **Iteration 2 (Constrained audit prompt)**:
  > Audit `src/advanced_tsunami.py`. (1) Re-derive by hand the gradient and Hessian of the binary focal loss FL = -α_t (1-p_t)^γ log p_t with respect to the raw margin z (p = σ(z)) and compare them with `focal_grad_hess`. (2) List every place where information from the test set (Year >= 2012) could influence a choice (hyperparameters, threshold, calibration, early stopping). (3) Check that the γ = 0 ablation uses exactly the same trees/α as the focal model. (4) Say which assumptions of the paired bootstrap might be violated (independence of events, aftershock sequences). Do not modify code; answer with a numbered list.
- **Verification**:
  - Analytic gradient/Hessian checked against central finite differences (max relative error `3.9e-8`) with an `assert` in `src/advanced_tsunami.py`.
  - TreeSHAP additivity verified (`base + Σ SHAP = margin`, max error `1.9e-6`).
  - All 3 scripts reproduced cleanly with seed 42; tables saved in `report/results/*.csv`.

## Entry 4 — [Author: Maximilien Studer (Member 3)]
- **Stage**: Volet 2 — `MMI Int` Regression & Temporal Validation
- **Goal**: Develop a leak-free `MMI Int` regression workflow on the 822 earthquakes with recorded intensity using a chronological split (`Year < 2012` vs `>= 2012`).
- **Exact Prompt (with guardrails)**:
  > Develop an MMI Int regression workflow for the 822 earthquakes with recorded MMI Int in `Data/earthquakes_filtered.csv`.
  > Constraints:
  > 1. Restrict predictors strictly to `Latitude`, `Longitude`, `Focal Depth (km)`, and `Mag`; exclude post-event impact columns (`Deaths`, `Damage*`) to prevent target leakage.
  > 2. Use a chronological train/test split (`Year < 2012` for training, `Year >= 2012` for testing), wrap `StandardScaler` inside a pipeline for `Ridge`, and compare `DummyRegressor`, `Ridge`, `RandomForestRegressor`, and `GradientBoostingRegressor` using RMSE, MAE, and $R^2$.
- **Verification**:
  - Verified temporal test results (`src/mmi_regression.py`): Dummy RMSE `2.334` ($R^2=-0.712$), Ridge RMSE `2.093` ($R^2=-0.377$), RandomForest RMSE `2.134` ($R^2=-0.431$), GradientBoosting RMSE `2.106` ($R^2=-0.394$). Confirmed all four temporal test $R^2$ values are negative due to post-2012 target shift (train mean `7.29` vs test mean `5.78`).

## Entry 5 — [Author: Maximilien Studer (Member 3)]
- **Stage**: Volet 2 — Residual Diagnostics & Spatial `GroupKFold` Robustness
- **Goal**: Audit regression assumptions (residual normality and heteroscedasticity) and quantify geographic covariate shift via KMeans spatial `GroupKFold`.
- **Exact Prompt (with guardrails)**:
  > Extend `src/mmi_regression.py` to generate residual histograms and residuals-vs-predictions plots (`report/figures/residuals_<model>.png`), test residual normality with Shapiro-Wilk and heteroscedasticity with Spearman rank correlation on `|residuals|` vs predictions, and compare 5-fold random `KFold` $R^2$ against spatial `GroupKFold` $R^2$ using KMeans clusters on `(Latitude, Longitude)` for $k \in \{5, 8, 12\}$.
- **Verification**:
  - Verified all 4 residual figures (`report/figures/residuals_*.png`) and confirmed spatial `GroupKFold` $R^2$ collapses near zero (max `0.083` for Ridge at $k=12$) compared to random CV $R^2$ (`0.169`–`0.177`), proving random CV overstates geographic generalization.
