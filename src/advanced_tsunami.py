"""Step 3 (v0.3) - Out-of-course model: gradient boosting (XGBoost) trained with Focal Loss.

Owner: Member 2 (Benoit).

Scientific references
---------------------
* T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollar, "Focal Loss for Dense
  Object Detection", ICCV 2017 (arXiv:1708.02002).
* C. Wang, C. Deng, S. Wang, "Imbalance-XGBoost: leveraging weighted and focal
  losses for binary label-imbalanced classification with XGBoost",
  Pattern Recognition Letters 136 (2020) (arXiv:1908.01672).
* T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System", KDD 2016.

Why: the tsunami class is a 25 % minority and a missed tsunami (false negative)
is far more costly than a false alarm. Focal loss
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
down-weights the many easy, well-classified events (small, deep, inland quakes)
so that the boosting rounds concentrate on the hard, ambiguous ones (shallow
M6.5-7.5 events near the coast). gamma = 0 recovers the (alpha-weighted)
cross-entropy, which gives us a clean ablation.

XGBoost needs the gradient and the Hessian of the loss w.r.t. the raw margin z
(p = sigmoid(z)). With q = p_t, s = +1 if y = 1 else -1, u = 1 - q:
    dq/dz = s * q * u
    grad  = s * alpha_t * [gamma * q * u^gamma * log(q) - u^(gamma+1)]
    hess  = q * u * alpha_t * [gamma * u^gamma * log(q) - gamma^2 * q * u^(gamma-1) * log(q)
                               + (2*gamma + 1) * u^gamma]
Both are checked against finite differences in `check_focal_gradients()`.
The Hessian can become slightly negative for some (q, gamma); it is clipped to
a small positive value so that Newton steps stay well defined.

Run:  python src/advanced_tsunami.py
"""

from __future__ import annotations

import json

import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV

from baseline_tsunami import RANDOM_STATE, build_pipeline
from ensemble_tsunami import build_calibrated_voting, build_stacking, get_base_estimators
from step3_utils import (
    RESULTS_DIR,
    evaluate_model,
    get_cv,
    load_split,
    paired_bootstrap_pr_auc_diff,
    results_table,
    save_table,
)
from ensemble_tsunami import plot_pr_and_calibration

EPS = 1e-7
HESS_FLOOR = 1e-6
BEST_PARAMS_FILE = "focal_xgb_best_params.json"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def focal_loss_value(z: np.ndarray, y: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Per-sample focal loss as a function of the raw margin z."""
    p = np.clip(_sigmoid(z), EPS, 1 - EPS)
    q = np.where(y == 1, p, 1 - p)
    a = np.where(y == 1, alpha, 1 - alpha)
    return -a * (1 - q) ** gamma * np.log(q)


def focal_grad_hess(
    z: np.ndarray, y: np.ndarray, alpha: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic gradient and Hessian of the focal loss w.r.t. the margin z."""
    p = np.clip(_sigmoid(z), EPS, 1 - EPS)
    q = np.where(y == 1, p, 1 - p)
    s = np.where(y == 1, 1.0, -1.0)
    a = np.where(y == 1, alpha, 1 - alpha)
    u = 1 - q
    logq = np.log(q)
    grad = s * a * (gamma * q * u**gamma * logq - u ** (gamma + 1))
    # u**(gamma-1) is only reached multiplied by gamma; for gamma = 0 the term vanishes.
    u_gm1 = u ** (gamma - 1) if gamma >= 1 else np.where(gamma == 0, 0.0, u ** (gamma - 1))
    hess = q * u * a * (
        gamma * u**gamma * logq - gamma**2 * q * u_gm1 * logq + (2 * gamma + 1) * u**gamma
    )
    return grad, hess


def check_focal_gradients(seed: int = RANDOM_STATE) -> float:
    """Compare analytic grad/hess with central finite differences. Returns the max relative error."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2, 2000)
    y = rng.integers(0, 2, 2000)
    h = 1e-5
    worst = 0.0
    for alpha in (0.25, 0.5, 0.75):
        for gamma in (0.0, 1.0, 2.0, 3.0):
            g, H = focal_grad_hess(z, y, alpha, gamma)
            g_num = (focal_loss_value(z + h, y, alpha, gamma) - focal_loss_value(z - h, y, alpha, gamma)) / (2 * h)
            gp, _ = focal_grad_hess(z + h, y, alpha, gamma)
            gm, _ = focal_grad_hess(z - h, y, alpha, gamma)
            H_num = (gp - gm) / (2 * h)
            err_g = np.max(np.abs(g - g_num) / (np.abs(g_num) + 1e-6))
            err_h = np.max(np.abs(H - H_num) / (np.abs(H_num) + 1e-6))
            worst = max(worst, err_g, err_h)
    return float(worst)


class FocalXGBClassifier(BaseEstimator, ClassifierMixin):
    """scikit-learn compatible wrapper around xgboost.train with a custom focal-loss objective.

    A thin wrapper (instead of XGBClassifier(objective=callable)) keeps full
    control of the link function: predict_proba = sigmoid(raw margin), exactly
    the quantity the focal loss was differentiated against.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        gamma: float = 2.0,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        min_child_weight: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = RANDOM_STATE,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def _objective(self, preds: np.ndarray, dtrain: xgb.DMatrix):
        y = dtrain.get_label()
        grad, hess = focal_grad_hess(preds, y, self.alpha, self.gamma)
        return grad, np.maximum(hess, HESS_FLOOR)

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        dtrain = xgb.DMatrix(np.asarray(X, dtype=float), label=y)
        params = {
            "eta": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "lambda": self.reg_lambda,
            "base_score": 0.0,  # raw margin starts at 0 -> p = 0.5
            "tree_method": "hist",
            "nthread": 1,
            "seed": self.random_state,
        }
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.n_estimators, obj=self._objective)
        return self

    def decision_function(self, X) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(np.asarray(X, dtype=float)), output_margin=True)

    def predict_proba(self, X) -> np.ndarray:
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def tune_focal_xgb(X_train, y_train) -> GridSearchCV:
    """Grid search on the train set only (5-fold PR-AUC). gamma = 0 is the cross-entropy ablation."""
    pipe = build_pipeline(FocalXGBClassifier())
    grid = {
        "model__gamma": [0.0, 1.0, 2.0],
        "model__alpha": [0.25, 0.5, 0.75],
        "model__max_depth": [2, 3, 4],
    }
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=get_cv(), n_jobs=-1)
    search.fit(X_train, y_train)
    return search


def main() -> list[dict]:
    err = check_focal_gradients()
    print(f"Focal-loss gradient/Hessian check vs finite differences: max relative error = {err:.2e}")
    assert err < 1e-3, "Analytic focal-loss derivatives do not match finite differences"

    _, X_train, X_test, y_train, y_test = load_split()

    search = tune_focal_xgb(X_train, y_train)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"\nBest focal-XGBoost params (train CV PR-AUC = {search.best_score_:.3f}): {best}")
    cvres = search.cv_results_
    print("Mean CV PR-AUC by gamma (best over alpha/depth):")
    for g in (0.0, 1.0, 2.0):
        mask = np.array([p["model__gamma"] == g for p in cvres["params"]])
        print(f"  gamma={g:.0f}: {cvres['mean_test_score'][mask].max():.3f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / BEST_PARAMS_FILE).write_text(json.dumps(best, indent=2))

    # Ablation: same trees / alpha, but gamma = 0 (alpha-weighted cross-entropy)
    ablation = {**best, "gamma": 0.0}
    base = dict(get_base_estimators())
    candidates = [
        ("LogReg (baseline)", base["lr"]),
        ("RandomForest (v0.1)", base["rf"]),
        ("Soft Voting + sigmoid calibration (v0.2)", build_calibrated_voting()),
        ("Stacking (v0.2)", build_stacking()),
        (f"XGB weighted CE (gamma=0, ablation)", build_pipeline(FocalXGBClassifier(**ablation))),
        (f"XGB Focal Loss (gamma={best['gamma']:g}, alpha={best['alpha']:g})",
         build_pipeline(FocalXGBClassifier(**best))),
    ]
    results = [evaluate_model(n, e, X_train, y_train, X_test, y_test) for n, e in candidates]

    ref = results[0]
    print("\nPaired bootstrap of test PR-AUC difference vs LogReg baseline (95 % CI):")
    for r in results[1:]:
        d, lo, hi = paired_bootstrap_pr_auc_diff(y_test.to_numpy(), r["test_prob"], ref["test_prob"])
        verdict = "significant" if (lo > 0 or hi < 0) else "not significant"
        print(f"  {r['model']:<45s} dPR-AUC = {d:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")
    focal, ce = results[-1], results[-2]
    d, lo, hi = paired_bootstrap_pr_auc_diff(y_test.to_numpy(), focal["test_prob"], ce["test_prob"])
    print(f"Focal vs weighted CE (same trees): dPR-AUC = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    path = save_table(results_table(results), "advanced_results.csv")
    print(f"\nResults table saved to {path}")
    plot_pr_and_calibration(results, y_test, "advanced_pr_calibration.png")
    return results


if __name__ == "__main__":
    main()
