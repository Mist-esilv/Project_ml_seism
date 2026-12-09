"""Step 3 (v0.2) - Ensemble learning for tsunami triggering (Tsu).

Owner: Member 2 (Benoit).

Combines the v0.1 models (LogisticRegression, RandomForest, calibrated RBF-SVM)
plus HistGradientBoosting (advanced boosting version of the trees seen in
class) through:
  * Soft Voting (average of predicted probabilities),
  * Soft Voting + sigmoid calibration (CalibratedClassifierCV),
  * Stacking (out-of-fold base probabilities -> LogisticRegression meta-learner).

Leakage guardrails:
  * every base learner is a full Pipeline (feature engineering -> imputer ->
    scaler -> model), so all fitted statistics come from the training folds;
  * v0.1 hyperparameters were selected by Member 1 with GridSearchCV on the
    train set only (< 2012) and are re-used as fixed values here;
  * the stacking meta-learner is trained on *internal* out-of-fold predictions
    (cv=StratifiedKFold) and the whole stack is itself evaluated by an outer
    5-fold CV -> nested, the meta-learner never sees its own training labels;
  * the F2 threshold is picked on OOF train probabilities only (step3_utils).

Run:  python src/ensemble_tsunami.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from baseline_tsunami import RANDOM_STATE, build_pipeline
from step3_utils import (
    FIG_DIR,
    evaluate_model,
    get_cv,
    load_split,
    paired_bootstrap_pr_auc_diff,
    results_table,
    save_table,
)
from svm_tsunami import make_calibrated_svm


def get_base_estimators() -> list[tuple[str, object]]:
    """v0.1 models as leak-free pipelines, with hyperparameters tuned on train CV in v0.1."""
    return [
        (
            "lr",
            build_pipeline(
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
            ),
        ),
        (
            "rf",
            build_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,  # best params of random_forest_tsunami.py GridSearchCV
                    min_samples_leaf=1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            ),
        ),
        ("svm", build_pipeline(make_calibrated_svm(C=1.0, gamma="scale"))),  # best params of svm_tsunami.py
        (
            "hgb",
            build_pipeline(
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                )
            ),
        ),
    ]


def build_soft_voting():
    return VotingClassifier(estimators=get_base_estimators(), voting="soft", n_jobs=1)


def build_calibrated_voting():
    # Sigmoid (Platt) rather than isotonic: ~1 500 samples per calibration fold is
    # small for a non-parametric isotonic fit (Niculescu-Mizil & Caruana, 2005).
    return CalibratedClassifierCV(estimator=build_soft_voting(), method="sigmoid", cv=get_cv())


def build_stacking():
    return StackingClassifier(
        estimators=get_base_estimators(),
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
        cv=get_cv(),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )


def plot_pr_and_calibration(results: list[dict], y_test, filename: str) -> None:
    """Test-set PR curves + reliability diagram for a list of evaluated models."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_pr, ax_cal) = plt.subplots(1, 2, figsize=(12, 5))
    prevalence = float(np.mean(y_test))
    for r in results:
        prec, rec, _ = precision_recall_curve(y_test, r["test_prob"])
        ax_pr.plot(rec, prec, lw=1.6, label=f"{r['model']} (AP={r['test_pr_auc']:.3f})")
        frac_pos, mean_pred = calibration_curve(y_test, r["test_prob"], n_bins=10, strategy="quantile")
        ax_cal.plot(mean_pred, frac_pos, marker="o", ms=3, lw=1.3, label=f"{r['model']} (Brier={r['test_brier']:.3f})")
    ax_pr.axhline(prevalence, color="grey", ls="--", lw=1, label=f"No-skill ({prevalence:.2f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set, year >= 2012)",
              xlim=(0, 1), ylim=(0, 1.02))
    ax_cal.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Perfect calibration")
    ax_cal.set(xlabel="Mean predicted probability", ylabel="Observed tsunami frequency",
               title="Reliability diagram (test set, 10 quantile bins)", xlim=(0, 1), ylim=(0, 1))
    ax_pr.legend(fontsize=7, loc="lower left")
    ax_cal.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=180)
    plt.close(fig)


def main() -> list[dict]:
    _, X_train, X_test, y_train, y_test = load_split()
    print(
        f"Temporal split: train={len(X_train)} ({y_train.mean():.1%} tsunamis) | "
        f"test={len(X_test)} ({y_test.mean():.1%} tsunamis)"
    )

    candidates = [("Dummy (most_frequent)", build_pipeline(DummyClassifier(strategy="most_frequent")))]
    names = {"lr": "LogReg (baseline)", "rf": "RandomForest (v0.1)", "svm": "SVM-RBF calibrated (v0.1)",
             "hgb": "HistGradientBoosting (v0.2)"}
    candidates += [(names[k], est) for k, est in get_base_estimators()]
    candidates += [
        ("Soft Voting (LR+RF+SVM+HGB)", build_soft_voting()),
        ("Soft Voting + sigmoid calibration", build_calibrated_voting()),
        ("Stacking (meta = LogReg)", build_stacking()),
    ]

    results = [evaluate_model(name, est, X_train, y_train, X_test, y_test) for name, est in candidates]

    # Is any ensemble significantly better than the logistic-regression baseline?
    ref = next(r for r in results if r["model"].startswith("LogReg"))
    print("\nPaired bootstrap of test PR-AUC difference vs LogReg baseline (95 % CI):")
    for r in results:
        if r is ref or r["model"].startswith("Dummy"):
            continue
        d, lo, hi = paired_bootstrap_pr_auc_diff(y_test.to_numpy(), r["test_prob"], ref["test_prob"])
        verdict = "significant" if (lo > 0 or hi < 0) else "not significant"
        print(f"  {r['model']:<36s} dPR-AUC = {d:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")
        r["dpr_auc_vs_lr"] = (d, lo, hi)

    table = results_table(results)
    path = save_table(table, "ensemble_results.csv")
    print(f"\nResults table saved to {path}")
    plot_pr_and_calibration([r for r in results if not r["model"].startswith("Dummy")], y_test,
                            "ensemble_pr_calibration.png")
    print(f"Figure saved to {FIG_DIR / 'ensemble_pr_calibration.png'}")
    return results


if __name__ == "__main__":
    main()
