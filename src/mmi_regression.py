from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import shapiro, spearmanr
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Data" / "earthquakes_filtered.csv"
FIG_DIR = PROJECT_ROOT / "report" / "figures"
RESULTS_DIR = PROJECT_ROOT / "report" / "results"

FEATURES = ["Latitude", "Longitude", "Focal Depth (km)", "Mag"]  # Post-event cols (Deaths/Damage) excluded
TARGET = "MMI Int"
SPLIT_YEAR = 2012
RANDOM_STATE = 42


def load_data(filepath: Path = DATA_PATH) -> pd.DataFrame:
    """Load filtered earthquakes with valid MMI Int and immediate seismic features."""
    df = pd.read_csv(filepath, sep=";").dropna(how="all")
    df = df.dropna(subset=FEATURES + [TARGET, "Year"]).reset_index(drop=True)
    print(f"{len(df)} earthquakes with recorded {TARGET}")
    return df


def temporal_split(
    df: pd.DataFrame, split_year: int = SPLIT_YEAR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Chronological train/test split (< split_year vs >= split_year)."""
    train = df[df["Year"] < split_year]
    test = df[df["Year"] >= split_year]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def get_models() -> dict[str, object]:
    """Return baseline and standard regressors (leak-free scaling inside pipeline)."""
    return {
        "Dummy": DummyRegressor(strategy="mean"),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def plot_residuals(name: str, y_true: pd.Series, pred: np.ndarray, out_dir: Path = FIG_DIR) -> None:
    """Save residual histogram and residuals-vs-predictions scatter plot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = y_true - pred
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(res, bins=30, color="#4C78A8", edgecolor="white")
    ax[0].axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax[0].set_xlabel("Residuals (true - predicted)")
    ax[0].set_ylabel("Count")
    ax[0].set_title(f"{name} - residual histogram")

    ax[1].scatter(pred, res, s=12, alpha=0.65, color="#4C78A8")
    ax[1].axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax[1].set_xlabel("Predicted MMI Int")
    ax[1].set_ylabel("Residuals")
    ax[1].set_title(f"{name} - residuals vs predictions")

    fig.tight_layout()
    fig.savefig(out_dir / f"residuals_{name}.png", dpi=180)
    plt.close(fig)


def residual_checks(y_true: pd.Series, y_pred: np.ndarray, name: str) -> dict[str, float]:
    """Run Shapiro-Wilk normality test and Spearman heteroscedasticity test on residuals."""
    res = np.asarray(y_true) - np.asarray(y_pred)
    _, p_shapiro = shapiro(res)
    if np.isclose(np.std(y_pred), 0.0):
        corr_pearson, rho_spearman, p_spearman = 0.0, 0.0, 1.0
    else:
        corr_pearson = float(np.corrcoef(y_pred, np.abs(res))[0, 1])
        rho_spearman, p_spearman = spearmanr(y_pred, np.abs(res))
        rho_spearman, p_spearman = float(rho_spearman), float(p_spearman)

    print(
        f"  {name:18s}: bias={res.mean():+.2f} | Shapiro p={p_shapiro:.3f} | "
        f"corr(pred,|res|)={corr_pearson:+.2f} | Spearman rho={rho_spearman:+.2f} (p={p_spearman:.3f})"
    )
    return {
        "model": name,
        "bias": float(res.mean()),
        "shapiro_p": float(p_shapiro),
        "pearson_abs_res": corr_pearson,
        "spearman_rho": rho_spearman,
        "spearman_p": p_spearman,
    }


def evaluate_temporal(
    models: dict[str, object],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit models on train (<2012), evaluate on temporal test (>=2012), and save diagnostics."""
    metric_rows = []
    diag_rows = []
    print("\n=== TEMPORAL TEST RESIDUAL DIAGNOSTICS (>= 2012) ===")
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metric_rows.append(
            {
                "model": name,
                "RMSE": float(mean_squared_error(y_test, pred) ** 0.5),
                "MAE": float(mean_absolute_error(y_test, pred)),
                "R2": float(r2_score(y_test, pred)),
            }
        )
        plot_residuals(name, y_test, pred)
        diag_rows.append(residual_checks(y_test, pred, name))

    metrics_df = pd.DataFrame(metric_rows)
    diag_df = pd.DataFrame(diag_rows)
    print("\n=== TEMPORAL TEST METRICS (>= 2012) ===")
    print(metrics_df.round(3).to_string(index=False))
    return metrics_df, diag_df


def spatial_validation(df: pd.DataFrame, cluster_sizes: tuple[int, ...] = (5, 8, 12), n_splits: int = 5) -> pd.DataFrame:
    """Compare random 5-fold CV against spatially grouped GroupKFold CV (KMeans clusters)."""
    X, y = df[FEATURES], df[TARGET]
    coords = df[["Latitude", "Longitude"]]
    models = get_models()

    summary: dict[str, dict[str, float]] = {name: {"model": name} for name in models}
    for k in cluster_sizes:
        groups = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(coords)
        for name, model in models.items():
            r2_spat = float(
                cross_val_score(model, X, y, scoring="r2", cv=GroupKFold(n_splits), groups=groups).mean()
            )
            summary[name][f"Spatial_R2_k{k}"] = r2_spat

    for name, model in models.items():
        r2_rand = float(
            cross_val_score(
                model, X, y, scoring="r2", cv=KFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
            ).mean()
        )
        summary[name]["Random_CV_R2"] = r2_rand

    spatial_df = pd.DataFrame(summary.values())
    print("\n=== SPATIAL GROUPKFOLD vs RANDOM CV (R2) ===")
    print(spatial_df.round(3).to_string(index=False))
    return spatial_df


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = temporal_split(df)
    print(
        f"Temporal split (<{SPLIT_YEAR} vs >={SPLIT_YEAR}): "
        f"Train={len(y_train)} (mean MMI={y_train.mean():.2f}) | "
        f"Test={len(y_test)} (mean MMI={y_test.mean():.2f})"
    )

    metrics_df, diag_df = evaluate_temporal(get_models(), X_train, X_test, y_train, y_test)
    spatial_df = spatial_validation(df)

    metrics_df.to_csv(RESULTS_DIR / "mmi_temporal_results.csv", index=False)
    diag_df.to_csv(RESULTS_DIR / "mmi_residual_diagnostics.csv", index=False)
    spatial_df.to_csv(RESULTS_DIR / "mmi_spatial_validation.csv", index=False)
    print(f"\nSaved MMI results to {RESULTS_DIR} and residual figures to {FIG_DIR}")
