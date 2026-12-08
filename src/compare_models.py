from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from baseline_tsunami import (
    RANDOM_STATE,
    SPLIT_YEAR,
    build_pipeline,
    load_filtered_data,
    optimize_threshold_cv,
    temporal_train_test_split,
)
from svm_tsunami import make_calibrated_svm


def bootstrap_ci(
    y_true: np.ndarray,
    y_score_or_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% percentile bootstrap CI on test predictions."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score_or_pred))
    samples = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        # Skip degenerate resamples containing only one class
        if len(np.unique(y_true[idx])) < 2:
            continue
        samples.append(float(metric_fn(y_true[idx], y_score_or_pred[idx])))
    low, high = np.percentile(samples, [2.5, 97.5])
    return point, float(low), float(high)


def tune_hist_gb(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Tune HistGradientBoostingClassifier on train only using PR-AUC."""
    pipe = build_pipeline(
        HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    )
    param_grid = {
        "model__max_iter": [100, 200],
        "model__max_depth": [3, 5, 8],
        "model__learning_rate": [0.03, 0.08],
        "model__min_samples_leaf": [10, 20],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def get_v01_models(X_train: pd.DataFrame, y_train: pd.Series) -> list[tuple[str, object, bool]]:
    """Build and tune all AutoML v0.1 models strictly on X_train."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Dummy baseline
    dummy = build_pipeline(DummyClassifier(strategy="most_frequent"))

    # 2. Logistic Regression baseline
    logreg = build_pipeline(
        LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        )
    )

    # 3. Tuned Random Forest (train-only GridSearchCV)
    rf_search = GridSearchCV(
        estimator=build_pipeline(
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            )
        ),
        param_grid={
            "model__n_estimators": [200, 400],
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 3, 5],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)

    # 4. Tuned Calibrated RBF SVM (train-only GridSearchCV)
    svm_search = GridSearchCV(
        estimator=build_pipeline(make_calibrated_svm()),
        param_grid={
            "model__estimator__C": [0.1, 1.0, 5.0, 10.0],
            "model__estimator__gamma": ["scale", 0.05, 0.1, 0.3],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    svm_search.fit(X_train, y_train)

    # 5. Tuned HistGradientBoosting (train-only GridSearchCV)
    hgb_search = tune_hist_gb(X_train, y_train)
    print(f"Best HistGradientBoosting params: {hgb_search.best_params_}")

    return [
        ("Dummy", dummy, False),
        ("LogisticRegression", logreg, True),
        ("RandomForest (tuned)", rf_search.best_estimator_, True),
        ("SVM RBF (calibrated)", svm_search.best_estimator_, True),
        ("HistGradientBoosting (tuned)", hgb_search.best_estimator_, True),
    ]


def plot_pr_roc_curves(
    y_test: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save comparative Precision-Recall and ROC curves on the temporal test set."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    baseline_rate = float(y_test.mean())
    axes[0].axhline(
        baseline_rate,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"No-skill ({baseline_rate:.2f})",
    )
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random (0.50)")

    for name, y_prob in probs_by_model.items():
        if name == "Dummy":
            continue
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        axes[0].plot(rec, prec, linewidth=2.0, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        axes[1].plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC={auc:.3f})")

    axes[0].set_title(f"Precision-Recall Curves (Temporal Test >= {SPLIT_YEAR})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8.5)

    axes[1].set_title(f"ROC Curves (Temporal Test >= {SPLIT_YEAR})")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_calibration_curves(
    y_test: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save comparative calibration (reliability) diagram on the temporal test set."""
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")

    for name, y_prob in probs_by_model.items():
        if name == "Dummy":
            continue
        brier = brier_score_loss(y_test, y_prob)
        CalibrationDisplay.from_predictions(
            y_test,
            y_prob,
            n_bins=8,
            strategy="quantile",
            name=f"{name} (Brier={brier:.3f})",
            ax=ax,
        )

    ax.set_title(f"Calibration Curves (Temporal Test >= {SPLIT_YEAR})")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_filtered_data(project_root / "Data" / "earthquakes_filtered.csv")
    X_train, X_test, y_train, y_test = temporal_train_test_split(df, SPLIT_YEAR)
    y_test_np = y_test.to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = get_v01_models(X_train, y_train)

    rows = []
    probs_by_model: dict[str, np.ndarray] = {}

    for name, pipe, opt_thresh in models:
        # 1. CV PR-AUC on train only
        oof_probs = np.zeros(len(y_train), dtype=float)
        fold_pr_aucs = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            va_prob = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_probs[va_idx] = va_prob
            fold_pr_aucs.append(average_precision_score(y_train.iloc[va_idx], va_prob))

        cv_pr_mean = float(np.mean(fold_pr_aucs))
        cv_pr_std = float(np.std(fold_pr_aucs))

        if opt_thresh:
            best_t, cv_f2 = optimize_threshold_cv(pipe, X_train, y_train, cv=cv, beta=2.0)
        else:
            best_t, cv_f2 = 0.50, 0.0

        # 2. Final fit on full train and evaluation on temporal test (>= 2012)
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= best_t).astype(int)
        probs_by_model[name] = y_prob

        pr_pt, pr_lo, pr_hi = bootstrap_ci(y_test_np, y_prob, average_precision_score)
        f2_pt, f2_lo, f2_hi = bootstrap_ci(
            y_test_np,
            y_pred,
            lambda yt, yp: fbeta_score(yt, yp, beta=2, zero_division=0),
        )
        rec_pt, rec_lo, rec_hi = bootstrap_ci(
            y_test_np,
            y_pred,
            lambda yt, yp: recall_score(yt, yp, zero_division=0),
        )
        prec_pt = float(precision_score(y_test_np, y_pred, zero_division=0))
        brier_pt = float(brier_score_loss(y_test_np, y_prob))
        fn_count = int(((y_test_np == 1) & (y_pred == 0)).sum())

        rows.append(
            {
                "Model": name,
                "CV_PR_AUC": f"{cv_pr_mean:.3f} ± {cv_pr_std:.3f}",
                "CV_Threshold": round(best_t, 2),
                "CV_F2": round(cv_f2, 3),
                "Test_PR_AUC_95CI": f"{pr_pt:.3f} [{pr_lo:.3f}, {pr_hi:.3f}]",
                "Test_F2_95CI": f"{f2_pt:.3f} [{f2_lo:.3f}, {f2_hi:.3f}]",
                "Test_Recall_95CI": f"{rec_pt:.3f} [{rec_lo:.3f}, {rec_hi:.3f}]",
                "Test_Precision": round(prec_pt, 3),
                "Test_Brier": round(brier_pt, 3),
                "Test_FN": fn_count,
            }
        )

    results_df = pd.DataFrame(rows)
    out_csv = project_root / "report" / "v01_model_comparison.csv"
    results_df.to_csv(out_csv, index=False)

    plot_pr_roc_curves(y_test_np, probs_by_model, fig_dir / "v01_pr_roc_curves.png")
    plot_calibration_curves(y_test_np, probs_by_model, fig_dir / "v01_calibration_curve.png")

    print("\n=== COMPARATIF AUTOML v0.1 (IC 95% BOOTSTRAP SUR TEST >= 2012) ===")
    print(results_df.to_string(index=False))
    print(f"\nTableau sauvegardé : {out_csv}")
    print(f"Figures sauvegardées : {fig_dir / 'v01_pr_roc_curves.png'} et {fig_dir / 'v01_calibration_curve.png'}")
