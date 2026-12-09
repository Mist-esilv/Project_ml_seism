"""Step 3 - Explainability (SHAP) and false-negative (missed tsunami) analysis.

Owner: Member 2 (Benoit).

* SHAP values (Lundberg & Lee, NeurIPS 2017; exact TreeSHAP: Lundberg et al.,
  Nature Machine Intelligence 2020) of the focal-loss XGBoost model, computed on
  the test set (>= 2012). Values are in log-odds (raw margin) units, which is
  the space the focal loss is optimised in. Additivity is checked numerically:
  base value + sum(SHAP) must equal the model margin for every event.
* SHAP is computed on the *scaled* matrix the trees were trained on, but the
  plots display the *unscaled* engineered feature values (km, magnitude, 0/1)
  so that axes are physically readable. Trees are invariant to monotone
  scaling, so attributions are identical.
* False-negative analysis: every test tsunami missed by at least one of the
  main models (LogReg baseline, RandomForest v0.1, calibrated soft voting v0.2,
  focal XGBoost v0.3) at its CV-chosen F2 threshold.

SHAP explains *the model*, not the physics: a high attribution means
"the model relies on this feature", not "this feature causes tsunamis".

Run:  python src/explainability_tsunami.py   (after advanced_tsunami.py)
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from advanced_tsunami import BEST_PARAMS_FILE, FocalXGBClassifier, tune_focal_xgb
from baseline_tsunami import SPLIT_YEAR, build_pipeline
from ensemble_tsunami import build_calibrated_voting, get_base_estimators
from step3_utils import FIG_DIR, RESULTS_DIR, evaluate_model, load_split, save_table


def load_best_params(X_train, y_train) -> dict:
    path = RESULTS_DIR / BEST_PARAMS_FILE
    if path.exists():
        return json.loads(path.read_text())
    print("Best params not found -> re-running the train-only grid search")
    search = tune_focal_xgb(X_train, y_train)
    return {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def shap_analysis(focal_pipe, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Exact TreeSHAP on the fitted focal XGBoost; returns (shap values, display features, base value)."""
    pre = focal_pipe[:-1]  # feat_eng -> imputer -> scaler (fitted on train only)
    model = focal_pipe.named_steps["model"]
    feat_names = list(focal_pipe.named_steps["feat_eng"].transform(X_test.iloc[:1]).columns)
    Z = pre.transform(X_test)
    display = pd.DataFrame(
        focal_pipe[:-1][:-1].transform(X_test), columns=feat_names, index=X_test.index
    )  # imputed, unscaled -> physical units

    explainer = shap.TreeExplainer(model.booster_)
    sv = explainer.shap_values(Z)
    base = float(np.ravel(explainer.expected_value)[0])

    margin = model.decision_function(Z)
    additivity_err = float(np.max(np.abs(base + sv.sum(axis=1) - margin)))
    print(f"SHAP additivity check: max |base + sum(SHAP) - margin| = {additivity_err:.2e}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(sv, display, show=False, plot_size=(8, 5))
    plt.title(f"SHAP summary - focal XGBoost, test set (year >= {SPLIT_YEAR})\n"
              "x-axis: contribution to tsunami log-odds", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary_focal_xgb.png", dpi=180)
    plt.close()

    plt.figure()
    shap.dependence_plot("Mag", sv, display, interaction_index="is_ocean", show=False)
    plt.title("SHAP dependence of magnitude (colour = epicentre at sea)", fontsize=10)
    plt.ylabel("SHAP value for Mag (log-odds)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_dependence_mag.png", dpi=180)
    plt.close()

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feat_names).sort_values(ascending=False)
    print("\nGlobal importance (mean |SHAP|, log-odds):")
    print(mean_abs.round(3).to_string())
    save_table(mean_abs.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}),
               "shap_global_importance.csv")
    return sv, display, base


def waterfall(sv: np.ndarray, display: pd.DataFrame, base: float, row: int, title: str, filename: str) -> None:
    expl = shap.Explanation(values=sv[row], base_values=base, data=display.iloc[row].round(3).values,
                            feature_names=list(display.columns))
    plt.figure()
    shap.plots.waterfall(expl, show=False)
    plt.title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_split()
    best = load_best_params(X_train, y_train)
    print(f"Focal XGBoost params (selected on train CV): {best}")

    base_est = dict(get_base_estimators())
    models = {
        "LogReg": base_est["lr"],
        "RF_v0.1": base_est["rf"],
        "Voting_cal_v0.2": build_calibrated_voting(),
        "FocalXGB_v0.3": build_pipeline(FocalXGBClassifier(**best)),
    }
    res = {k: evaluate_model(k, m, X_train, y_train, X_test, y_test, verbose=False) for k, m in models.items()}
    for k, r in res.items():
        print(f"{k:<16s} threshold={r['threshold']:.2f}  FN={r['fn']}  FP={r['fp']}")

    # ---- SHAP on focal XGBoost
    focal = res["FocalXGB_v0.3"]["fitted"]
    sv, display, base = shap_analysis(focal, X_test, y_test)

    # ---- False negatives: test tsunamis missed by at least one model
    test_df = df.loc[X_test.index, ["Year", "Location Name", "Latitude", "Longitude", "Focal Depth (km)", "Mag"]].copy()
    test_df["is_ocean"] = display["is_ocean"].astype(int)
    missed_any = np.zeros(len(X_test), dtype=bool)
    for k, r in res.items():
        test_df[f"p_{k}"] = r["test_prob"].round(3)
        miss = (y_test.to_numpy() == 1) & (r["test_prob"] < r["threshold"])
        test_df[f"missed_{k}"] = miss
        missed_any |= miss
    fn = test_df[missed_any].copy()
    fn["n_models_missing"] = fn[[c for c in fn.columns if c.startswith("missed_")]].sum(axis=1)
    fn = fn.sort_values(["n_models_missing", "Mag"], ascending=[False, True])
    pd.set_option("display.width", 250)
    print(f"\nTest tsunamis missed by at least one model ({len(fn)} of {int(y_test.sum())}):")
    print(fn.drop(columns=[c for c in fn.columns if c.startswith("missed_")]).to_string())
    save_table(fn.reset_index(names="row_id"), "false_negatives.csv")

    # Context: how do missed tsunamis compare with the typical tsunami / non-tsunami test event?
    ctx = test_df.assign(y=y_test.to_numpy()).groupby("y")[["Mag", "Focal Depth (km)", "is_ocean"]].median()
    print("\nMedian profile of test events (y=1 tsunami):")
    print(ctx.to_string())

    # Waterfall for the focal-XGB false negative with the lowest predicted probability,
    # and for the most confident true positive (contrast for the report).
    pos = np.where(y_test.to_numpy() == 1)[0]
    p_focal = res["FocalXGB_v0.3"]["test_prob"]
    thr = res["FocalXGB_v0.3"]["threshold"]
    fn_rows = [i for i in pos if p_focal[i] < thr]
    if fn_rows:
        i = min(fn_rows, key=lambda j: p_focal[j])
        loc = df.loc[X_test.index[i], "Location Name"]
        waterfall(sv, display, base, i,
                  f"Missed tsunami: {loc} ({int(df.loc[X_test.index[i], 'Year'])}), "
                  f"p={p_focal[i]:.2f} < threshold {thr:.2f}", "shap_waterfall_false_negative.png")
    i = max(pos, key=lambda j: p_focal[j])
    loc = df.loc[X_test.index[i], "Location Name"]
    waterfall(sv, display, base, i,
              f"Detected tsunami: {loc} ({int(df.loc[X_test.index[i], 'Year'])}), p={p_focal[i]:.2f}",
              "shap_waterfall_true_positive.png")
    print(f"\nFigures saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
