# AI Audit — "Catch & Correct" Report (≥ 4 Substantive Flaws, min. 1 per student)

Document at least 4 concrete flaws caught in AI-generated code or statistical reasoning, their root cause, and the verified fix.

## Flaw 1 — [Author: Member X]
- **Location**: (file / function / commit)
- **Flaw Detected**: (e.g., preprocessing leakage, wrong metric for imbalanced classes, violated statistical assumption)
- **Root Cause**:
- **Fix Applied**:
- **Verification**:

## Flaw 2 — [Author: Member X]
- **Location**:
- **Flaw Detected**:
- **Root Cause**:
- **Fix Applied**:
- **Verification**:

## Flaw M2-1 — [Author: Member 2 — Benoit] — Over-claimed benefit of Focal Loss
- **Location**: `plan.md` (AI-drafted action plan, Member 2 section) → `src/advanced_tsunami.py`
- **Flaw Detected**: The AI-generated plan recommended XGBoost + Focal Loss as "very justified for the 75/25 imbalance and the cost of false negatives", implicitly predicting a gain. No ablation was planned, so any improvement would have been credited to Focal Loss without proof.
- **Root Cause**: The AI transferred a result from dense object detection (Lin et al., 2017: about 1:1000 imbalance dominated by trivially easy negatives) to a moderately imbalanced (1:3) tabular problem, without checking that the mechanism applies.
- **Fix Applied**: Added γ = 0 (α-weighted cross-entropy) to the train-CV grid as an ablation. Evaluated the γ = 0 model with the same trees and α. Added a paired bootstrap of the PR-AUC difference. Rewrote the report conclusion: the recommended model is now the calibrated soft-voting ensemble, not the focal model.
- **Verification**: Best train-CV PR-AUC per γ: 0.805 (γ=0) / 0.805 (γ=1) / 0.804 (γ=2). On the test set, focal vs. γ=0: ΔPR-AUC = +0.001, 95 % CI [−0.006, +0.010], so no significant gain. Focal loss only moves the trade-off (52 vs. 60 false alarms, but 8 vs. 6 missed tsunamis).
- **Version update**: commit `<hash to fill after commit>` (`src/advanced_tsunami.py`, `report/sections/step3_member2.tex`)

## Flaw M2-2 — [Author: Member 2 — Benoit] — Overfitting of v0.1 tree models never measured
- **Location**: `src/random_forest_tsunami.py`, `src/baseline_tsunami.py::evaluate_baseline` (AI-generated v0.1 scripts)
- **Flaw Detected**: The v0.1 evaluation printed only CV and test scores, never the in-sample training score, so the overfitting / underfitting diagnosis required by the guidelines was impossible. The tuned Random Forest (`max_depth=10`, `min_samples_leaf=1`) memorises the training set.
- **Root Cause**: The AI optimised for the reported metric (CV PR-AUC) and treated "good CV" as "no overfitting problem", skipping the train-vs-validation gap.
- **Fix Applied**: The Step 3 protocol (`src/step3_utils.py::evaluate_model`) reports the train PR-AUC, the OOF CV PR-AUC and their gap for every model. The report discusses it in "Limitations of version 0.1".
- **Verification**: Gap: Random Forest +0.212 (train 0.995 vs. CV 0.783), HistGradientBoosting +0.185, logistic regression +0.005, focal XGBoost (depth 3, subsampling) +0.111. See `report/results/ensemble_results.csv`.
- **Version update**: commit `<hash to fill after commit>` (`src/step3_utils.py`)
