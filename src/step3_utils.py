"""Shared evaluation protocol for Step 3 (ensembles, out-of-course model, SHAP).

Owner: Member 2 (Benoit).

Protocol (identical for every model so that comparisons are fair):
  1. Out-of-fold (OOF) probabilities on the train set (< 2012) with the same
     5-fold StratifiedKFold as v0.1 (RANDOM_STATE = 42).
  2. CV PR-AUC and the F2-optimal threshold are computed from those OOF
     probabilities only -> the test set (>= 2012) never influences any choice.
  3. In-sample train PR-AUC is also reported: the gap (train - CV) is our
     overfitting diagnostic.
  4. The model is refit on the full train set and evaluated once on the test set.
  5. 95 % confidence intervals on the test metrics via a non-parametric
     bootstrap (1 000 resamples of the 441 test events), plus a *paired*
     bootstrap of the PR-AUC difference against a reference model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from baseline_tsunami import (
    RANDOM_STATE,
    SPLIT_YEAR,
    load_filtered_data,
    temporal_train_test_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "report" / "figures"
RESULTS_DIR = PROJECT_ROOT / "report" / "results"
N_BOOTSTRAP = 1000
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def get_cv() -> StratifiedKFold:
    """Same CV splitter as v0.1 (baseline / RF / SVM scripts)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def load_split():
    """Load filtered data and return the temporal split (train < 2012, test >= 2012)."""
    df = load_filtered_data(PROJECT_ROOT / "Data" / "earthquakes_filtered.csv")
    X_train, X_test, y_train, y_test = temporal_train_test_split(df, SPLIT_YEAR)
    return df, X_train, X_test, y_train, y_test


def best_f2_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """F2-optimal threshold on a grid. Must only be called on OOF (train) probabilities."""
    scores = [
        fbeta_score(y_true, (probs >= t).astype(int), beta=2, zero_division=0)
        for t in THRESHOLDS
    ]
    i = int(np.argmax(scores))
    return float(THRESHOLDS[i]), float(scores[i])


def bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap 95 % CI for PR-AUC, recall, precision and F2 on the test set."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    stats = {"pr_auc": [], "recall": [], "precision": [], "f2": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, pb = y_true[idx], probs[idx]
        if yt.sum() == 0:  # degenerate resample (practically never with 98 positives)
            continue
        yp = (pb >= threshold).astype(int)
        stats["pr_auc"].append(average_precision_score(yt, pb))
        stats["recall"].append(recall_score(yt, yp, zero_division=0))
        stats["precision"].append(precision_score(yt, yp, zero_division=0))
        stats["f2"].append(fbeta_score(yt, yp, beta=2, zero_division=0))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def paired_bootstrap_pr_auc_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """Paired bootstrap of PR-AUC(a) - PR-AUC(b) on the same resampled test events.

    Returns (observed difference, CI low, CI high). If the CI contains 0, the
    difference is not statistically significant at the 5 % level.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.sum() == 0:
            continue
        diffs.append(
            average_precision_score(yt, probs_a[idx]) - average_precision_score(yt, probs_b[idx])
        )
    observed = average_precision_score(y_true, probs_a) - average_precision_score(y_true, probs_b)
    return float(observed), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def evaluate_model(
    name: str,
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    verbose: bool = True,
) -> dict:
    """Run the full Step 3 protocol for one (unfitted) estimator/pipeline.

    Returns a dict with metrics, CIs, the refitted model and the test probabilities.
    """
    cv = get_cv()
    oof = cross_val_predict(clone(estimator), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, cv_f2 = best_f2_threshold(y_train.to_numpy(), oof)

    model = clone(estimator).fit(X_train, y_train)
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
    ci = bootstrap_ci(y_test.to_numpy(), test_prob, threshold)

    res = {
        "model": name,
        "train_pr_auc": float(average_precision_score(y_train, train_prob)),
        "cv_pr_auc": float(average_precision_score(y_train, oof)),
        "cv_f2": cv_f2,
        "threshold": threshold,
        "cv_brier": float(brier_score_loss(y_train, oof)),
        "test_pr_auc": float(average_precision_score(y_test, test_prob)),
        "test_pr_auc_ci": ci["pr_auc"],
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_recall_ci": ci["recall"],
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_precision_ci": ci["precision"],
        "test_f2": float(fbeta_score(y_test, test_pred, beta=2, zero_division=0)),
        "test_f2_ci": ci["f2"],
        "test_brier": float(brier_score_loss(y_test, test_prob)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "fitted": model,
        "oof_prob": oof,
        "test_prob": test_prob,
    }
    if verbose:
        print_result(res)
    return res


def _fmt_ci(v: float, ci: tuple[float, float]) -> str:
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def print_result(r: dict) -> None:
    gap = r["train_pr_auc"] - r["cv_pr_auc"]
    print(f"\n=== {r['model']} ===")
    print(
        f"Train PR-AUC (in-sample): {r['train_pr_auc']:.3f} | CV PR-AUC (OOF): {r['cv_pr_auc']:.3f} "
        f"| overfit gap: {gap:+.3f} | CV F2: {r['cv_f2']:.3f} @ threshold {r['threshold']:.2f}"
    )
    print(
        f"Test >= {SPLIT_YEAR} -> PR-AUC {_fmt_ci(r['test_pr_auc'], r['test_pr_auc_ci'])} | "
        f"Recall {_fmt_ci(r['test_recall'], r['test_recall_ci'])} | "
        f"Precision {_fmt_ci(r['test_precision'], r['test_precision_ci'])} | "
        f"F2 {_fmt_ci(r['test_f2'], r['test_f2_ci'])} | Brier {r['test_brier']:.3f}"
    )
    print(f"Confusion (test): TP={r['tp']} FN={r['fn']} FP={r['fp']} TN={r['tn']}")


def results_table(results: list[dict]) -> pd.DataFrame:
    """Flatten results into a table (CIs as 'low-high' strings) for the report."""
    rows = []
    for r in results:
        rows.append(
            {
                "model": r["model"],
                "train_pr_auc": round(r["train_pr_auc"], 3),
                "cv_pr_auc": round(r["cv_pr_auc"], 3),
                "overfit_gap": round(r["train_pr_auc"] - r["cv_pr_auc"], 3),
                "threshold": round(r["threshold"], 2),
                "test_pr_auc": round(r["test_pr_auc"], 3),
                "test_pr_auc_95ci": f"{r['test_pr_auc_ci'][0]:.3f}-{r['test_pr_auc_ci'][1]:.3f}",
                "test_recall": round(r["test_recall"], 3),
                "test_recall_95ci": f"{r['test_recall_ci'][0]:.3f}-{r['test_recall_ci'][1]:.3f}",
                "test_precision": round(r["test_precision"], 3),
                "test_f2": round(r["test_f2"], 3),
                "test_f2_95ci": f"{r['test_f2_ci'][0]:.3f}-{r['test_f2_ci'][1]:.3f}",
                "test_brier": round(r["test_brier"], 3),
                "FN": r["fn"],
                "FP": r["fp"],
            }
        )
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, filename: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    df.to_csv(path, index=False)
    return path
