# AI Audit — Group Maximilien Studer, Vivien Gruel, Benoît Payet

## Corrected errors

### Error 1 — Target leakage from post-event variables

- **What the AI proposed/risk:** Including Deaths and Damage as predictors of MMI Int would introduce target leakage because these are post-event variables and would not be available as valid immediate predictors.
- **How detected:** Feature review identified Deaths and Damage as post-event information.
- **Correction:** Exclude Deaths and Damage. Limit predictors to Latitude, Longitude, Focal Depth (km) and Mag, subject to confirmation with the team.
- **Evidence:** The report's stated feature set is latitude, longitude, focal depth and magnitude; it states that post-event variables such as Deaths and Damage are excluded.

### Error 2 — Random-CV performance overstated temporal usefulness

- **What the AI proposed/risk:** Initial random-CV evaluation using R2 alone suggested modest skill (R2 about 0.17), risking an unsupported impression of useful predictive performance.
- **How detected:** On the temporal test set (events from 2012 onward), all four models had negative R2. The training mean MMI Int was 7.29 and test mean was 5.78; at equal magnitude, post-2012 MMI Int was reported as about 1.0–1.6 points lower. This is a systematic temporal bias/shift.
- **Correction:** Report the temporal split and its metrics, residual diagnostics, and spatial GroupKFold results. State in the report that the model is not usable for decisions.
- **Evidence:** Temporal test R2 was -0.712 (Dummy), -0.377 (Ridge), -0.431 (Random Forest) and -0.394 (Gradient Boosting), versus random-CV R2 of -0.009, 0.169, 0.177 and 0.175 respectively. The report describes the temporal performance as limited predictability, not a deployable model.

## Unverified interpretation

A change in data source or measurement protocol is a possible explanation for the post-2012 drift, but this remains an unverified hypothesis.

## Checks still to run

- **Normality:** DONE in the current report, which cites Shapiro–Wilk tests on residuals. Confirm the underlying test outputs are retained with the analysis; do not infer results beyond those reported.
- **Homoscedasticity:** TO DO — perform and document a formal residual homoscedasticity check. The report currently gives the correlation between predictions and absolute residuals as a diagnostic, not a formal homoscedasticity test.
