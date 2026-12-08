# AI Prompt Log (4–6 High-Stakes Interactions, min. 1 per student)

Document here the exact prompts used for high-stakes ML decisions (schema constraints, leakage boundaries, statistical test selection, model selection & metrics).

## Entry 1 — [Author: Member X]
- **Stage**: Data Filtering / EDA / Preprocessing / Modeling
- **Goal**:
- **Exact Prompt (with guardrails)**:
  > ...
- **Constraints Specified**:
  - Data schema & allowed pre-event features (`Latitude`, `Longitude`, `Focal Depth (km)`, `Mag`)
  - Leakage boundaries (exclude post-event columns: `Deaths`, `Damage*`, `Houses*`, `MMI Int` for Tsunami, etc.)
  - Statistical assumptions & fallback procedures
- **Verification**:

## Entry 2 — [Author: Member X]
- **Stage**:
- **Goal**:
- **Exact Prompt (with guardrails)**:
  > ...
- **Constraints Specified**:
- **Verification**:

## Entry M2-1 — [Author: Member 2 — Benoit] — Step 3: ensembles, Focal Loss, SHAP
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
