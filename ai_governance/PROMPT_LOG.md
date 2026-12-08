# AI Prompt Log (4–6 High-Stakes Interactions, min. 1 per student)

Document here the exact prompts used for high-stakes ML decisions (schema constraints, leakage boundaries, statistical test selection, model selection & metrics).

## Entry 1 — [Author: Vivien (Member 1)]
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

## Entry 2 — [Author: Vivien (Member 1)]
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

## Entry 3 — [Author: Benoit (Member 2)] — Step 3: ensembles, Focal Loss, SHAP
- **Stage**: Modeling (Step 3, v0.2 / v0.3) + explainability
- **Tool**: Claude Code (Claude Opus 5.5), agentic mode with access to the repository
- **Goal**: Implement `src/ensemble_tsunami.py`, `src/advanced_tsunami.py`, `src/explainability_tsunami.py` and the report section for Member 2.
- **Bare prompt (first version, verbatim, French)**:
  > fait ma partie et ce qui n'est pas encore dans le plan.md
- **Why it is risky**: no metric, no split, no leakage boundary is stated. The constraints were only *implicit*, through the repository context the agent read: the "Membre 2" section of `plan.md` and the existing pipeline in `src/baseline_tsunami.py`.
- **Constraints actually enforced (taken from `plan.md` + existing code)**:
  - Allowed pre-event features only: `Latitude`, `Longitude`, `Focal Depth (km)`, `Mag` (+ derived geophysical features). Post-event columns (`Deaths`, `Damage*`, `Houses*`, `MMI Int`) excluded.
  - Temporal split `Year < 2012` (train) / `>= 2012` (test). Every preprocessing step lives inside a `Pipeline`.
  - Model selection and the F2 threshold on train CV only (out-of-fold probabilities). The test set is used once.
  - Metrics: PR-AUC, recall, F2, Brier score, 95 % bootstrap CI. Comparison with the baseline by **paired** bootstrap.
- **Constrained follow-up prompt (iteration 2 — to send and paste the answer summary here)**:
  > Audit `src/advanced_tsunami.py`. (1) Re-derive by hand the gradient and Hessian of the binary focal loss
  > FL = -α_t (1-p_t)^γ log p_t with respect to the raw margin z (p = σ(z)) and compare them with `focal_grad_hess`.
  > (2) List every place where information from the test set (Year >= 2012) could influence a choice
  > (hyperparameters, threshold, calibration, early stopping). (3) Check that the γ = 0 ablation uses exactly the
  > same trees/α as the focal model. (4) Say which assumptions of the paired bootstrap might be violated
  > (independence of events, aftershock sequences). Do not modify code; answer with a numbered list.
- **Verification performed**:
  - Analytic gradient/Hessian checked against central finite differences (max relative error 3.9e-8), with an `assert` in the script.
  - SHAP additivity: `base + Σ SHAP = margin` (max error 1.9e-6).
  - Results reproduced by re-running the 3 scripts (seed 42). Tables in `report/results/*.csv`.

## Entry 4 — [Author: Member 3 (TBD)]
- **Stage**: Volet 2 (`MMI Int` Regression) & Residual Diagnostics
- **Goal**: *(To be completed by Member 3)*
- **Exact Prompt (with guardrails)**:
  > ...
- **Constraints Specified**:
  - ...
- **Verification**:
