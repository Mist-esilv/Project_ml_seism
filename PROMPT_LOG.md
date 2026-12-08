# Prompt Log — Group XX

## Entry 1 — MMI Int regression

- **Date:** 2026-12
- **Member:** Member 3 [Name 3]
- **Tool:** AI assistant (LLM)
- **Prompt (summarized in English):** Develop an MMI Int regression workflow for 822 earthquakes using a temporal split (before 2012 for training; 2012 onward for testing), compare DummyRegressor, Ridge, RandomForestRegressor and GradientBoostingRegressor, and report RMSE, MAE and R2.
- **Output used:** A regression code skeleton and suggested evaluation structure.
- **What was modified/verified by the human:** The workflow/results were run and checked. Test-set results were confirmed as follows:

  | Model | RMSE | MAE | R2 |
  |---|---:|---:|---:|
  | DummyRegressor | 2.334 | 1.924 | -0.712 |
  | Ridge | 2.093 | 1.677 | -0.377 |
  | RandomForestRegressor | 2.134 | 1.749 | -0.431 |
  | GradientBoostingRegressor | 2.106 | 1.723 | -0.394 |

- **Verification:** Values match the temporal test-set results reported for 822 earthquakes (train: <2012; test: >=2012). All four test R2 values are negative.

## Entry 2 — Residual diagnostics and spatial validation

- **Date:** 2026-12
- **Member:** Member 3 [Name 3]
- **Tool:** AI assistant (LLM)
- **Prompt (summarized in English):** Add residual histograms and residuals-versus-predictions plots, saved as `residuals_<model>.png`, and evaluate spatial robustness using KMeans clusters of latitude/longitude with GroupKFold for 5, 8 and 12 clusters; compare with random cross-validation R2.
- **Output used:** Diagnostic and spatial-validation code/analysis structure.
- **What was modified/verified by the human:** The four residual plot files were available as `residuals_Dummy.png`, `residuals_Ridge.png`, `residuals_RandomForest.png` and `residuals_GradientBoosting.png`. The reported spatial and random-CV R2 values were checked:

  | Model | Spatial R2 (5 clusters) | Spatial R2 (8 clusters) | Spatial R2 (12 clusters) | Random-CV R2 |
  |---|---:|---:|---:|---:|
  | Dummy | -0.050 | -0.065 | -0.068 | -0.009 |
  | Ridge | -0.013 | 0.060 | 0.083 | 0.169 |
  | RandomForest | -0.061 | -0.021 | -0.010 | 0.177 |
  | GradientBoosting | -0.166 | -0.004 | 0.018 | 0.175 |

- **Verification:** Results match the spatial and random-fold R2 values reported in the MMI report. KMeans grouping uses latitude/longitude and spatial validation uses GroupKFold, as specified.
