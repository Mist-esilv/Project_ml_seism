from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

FEATURES = ["Latitude", "Longitude", "Focal Depth (km)", "Mag"]  # pas de Deaths/Damage = leakage
TARGET = "MMI Int"
FIG_DIR = Path("report/figures")


def load_data(filepath="data/earthquakes_filtered.csv"):
    df = pd.read_csv(filepath, sep=";").dropna(how="all")
    df = df.dropna(subset=FEATURES + [TARGET, "Year"])  # ~822 lignes attendues
    print(len(df), "séismes avec MMI Int")
    return df


def temporal_split(df):
    train = df[df["Year"] < 2012]
    test = df[df["Year"] >= 2012]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def get_models():
    return {
        "Dummy": DummyRegressor(strategy="mean"),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }


def evaluate(models, X_train, X_test, y_train, y_test):
    FIG_DIR = Path(__file__).resolve().parent / "report" / "figures"
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred),
        })
        plot_residuals(name, y_test, pred)
        residual_checks(y_test, pred, name) 
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def plot_residuals(name, y_true, pred):
    res = y_true - pred
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(res, bins=30)
    ax[0].set_xlabel("Residuals (true - predicted)")
    ax[0].set_ylabel("Count")
    ax[0].set_title(f"{name} - residual histogram")
    ax[1].scatter(pred, res, s=8)
    ax[1].axhline(0, color="red")
    ax[1].set_xlabel("Predicted MMI Int")
    ax[1].set_ylabel("Residuals")
    ax[1].set_title(f"{name} - residuals vs predictions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"residuals_{name}.png")
    plt.close(fig)

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = temporal_split(df)
        
def go():
    evaluate(get_models(), X_train, X_test, y_train, y_test)
    
    
def verif():
    print(df[["Year", TARGET]].describe())
    print("train :", y_train.describe().round(2).to_dict())
    print("test  :", y_test.describe().round(2).to_dict())
    print("n_train, n_test :", len(y_train), len(y_test))
    print(df.groupby(df["Year"] >= 2012)[FEATURES + [TARGET]].mean().round(2))
    print(df[FEATURES + [TARGET]].corr()[TARGET].round(2))
    print(df[FEATURES + [TARGET]].describe().T)
    print(df[TARGET].value_counts().sort_index())
    print(df.duplicated(subset=["Year", "Latitude", "Longitude", "Mag"]).sum())
    df["Mag_bin"] = pd.cut(df["Mag"], [0, 5.5, 6.5, 7.5, 10])
    print(df.groupby(["Mag_bin", df["Year"] >= 2012])[TARGET].agg(["mean", "count"]).round(2))
    print(df.groupby(df["Year"] // 10 * 10)[TARGET].agg(["mean", "count"]).round(2))
    
def crossval(): 
    from sklearn.model_selection import cross_val_score, KFold
    for name, m in get_models().items():
        s = cross_val_score(m, df[FEATURES], df[TARGET],
            cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
        print(name, s.mean().round(3))



def spatial_validation(df, n_clusters=8, n_splits=5):
    coords = df[["Latitude", "Longitude"]]
    groups = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(coords)
    print("taille des clusters :", pd.Series(groups).value_counts().sort_index().tolist())
    print(df.assign(cluster=groups).groupby("cluster")[["Latitude", "Longitude", TARGET]]
            .mean().round(2))

    X, y = df[FEATURES], df[TARGET]
    rows = []
    for name, model in get_models().items():
        r2_rand = cross_val_score(model, X, y, scoring="r2",
                                  cv=KFold(n_splits, shuffle=True, random_state=42)).mean()
        r2_spat = cross_val_score(model, X, y, scoring="r2",
                                  cv=GroupKFold(n_splits), groups=groups).mean()
        rows.append({"model": name,
                     "R2 KFold aléatoire": r2_rand,
                     "R2 GroupKFold spatial": r2_spat})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    



for k in (5, 8, 12):
    print(f"\n=== n_clusters = {k} ===")
    spatial_validation(df, n_clusters=k)
    
    
from scipy.stats import shapiro

def residual_checks(y_true, y_pred, name):
    res = y_true - y_pred
    stat, p = shapiro(res)
    corr = np.corrcoef(y_pred, np.abs(res))[0, 1]
    print(f"{name}: biais={res.mean():.2f}  Shapiro p={p:.3f}  corr(pred,|res|)={corr:.2f}")
    

go() 