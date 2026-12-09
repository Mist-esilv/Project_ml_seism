# Contributions & Module Ownership — Group Studer / Gruel / Payet

| Member | Assigned Module | Scope & Owned Files |
| :--- | :--- | :--- |
| **Vivien Gruel** (Member 1) | Module 1 — Data, EDA, Anti-Leakage Pipeline & AutoML v0.1 | Data filtering (`filter_earthquakes.py`, `read_earthquakes.py`), EDA & statistical tests (`src/eda_tsunami.py`), temporal split & geophysical feature engineering (`src/baseline_tsunami.py`), v0.1 models (`src/random_forest_tsunami.py`, `src/svm_tsunami.py`, `src/compare_models.py`), report section (`report/sections/member1_vivien.tex`), `requirements.txt` & Git integration |
| **Benoît Payet** (Member 2) | Module 2 — Step 3: Ensemble Learning, Out-of-Course Model & Explainability | Shared Step 3 evaluation protocol (`src/step3_utils.py`), Soft Voting / Stacking (`src/ensemble_tsunami.py`), out-of-course Focal-Loss XGBoost + ablation (`src/advanced_tsunami.py`), TreeSHAP & False Negative error analysis (`src/explainability_tsunami.py`), report section (`report/sections/step3_member2.tex`, `report/sections/references_member2.bib`) |
| **Maximilien Studer** (Member 3) | Module 3 — Volet 2 (`MMI Int` Regression), Spatial Robustness & Final Report | `MMI Int` regression, residual diagnostics & KMeans spatial `GroupKFold` (`src/mmi_regression.py`), business case & Volet 2 sections, final unified English LaTeX report (`report/Report_Group_Studer_Gruel_Payet.tex`) & governance audit |

## AI Usage Statement
Generative AI assistants (Copilot, Claude, Gemini/Antigravity) were used as engineering accelerators for scaffolding, diagnostics, and drafting. Every preprocessing step, statistical test, model evaluation, and claim was audited and verified by the module owners as documented in `ai_governance/PROMPT_LOG.md` and `ai_governance/AI_AUDIT.md`.
