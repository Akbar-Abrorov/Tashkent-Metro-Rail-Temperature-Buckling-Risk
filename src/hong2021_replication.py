"""
Faithful replication of Hong, Park & Cho (2021), Sensors 21(13):4606
("CNU RTPM"), applied to Tashkent.

What the paper did (and what we copy):
  * features - weather: air temperature, rainfall, wind speed, cloud cover,
    relative humidity; solar: TSI, solar azimuth, solar altitude
    (no raw date/time inputs, so the model does not depend on dates)
  * models   - XGBoost (main), SVM (RBF), Random Forest, ANN (one hidden
    layer, ReLU, Adam, learning rate 0.05, batch 100), PR2 (2nd-order
    polynomial regression)
  * tuning   - GridSearchCV with 5-fold cross-validation (XGBoost, SVM, RF);
               to save time we tune on the first split and reuse the best
               settings for the other repeats
  * protocol - random 70/30 train/test split, repeated 5 times, averaged
  * scores   - MAE, R2, RMSE over the whole range AND for rail > 40 C;
    error range (box plot); XGBoost feature importance; comparison with
    the empirical Hunt model (rail max = 1.5 x air max)

What we add:
  * the same models under a CHRONOLOGICAL split (train on the past, test on
    the most recent period). A random split puts the hour before and after
    every test hour into training, which flatters the scores; reporting
    both shows how much.
  * the US industry rule of thumb (rail max = air max + 17 C / 30 F).
  * hours-above-55 C detection, the threshold Tashkent Metro uses.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import korean_recipe as kr  # noqa: E402  (sun features from the Korean lab's own code)

WEATHER_FEATURES = ["air_temp_c", "precip_mm", "wind_speed_ms", "cloud_cover_okta", "rel_humidity_pct"]
SOLAR_FEATURES = ["TSI", "sun_azimuth", "sun_altitude"]
HIGH_C = 40.0
SVM_MAX_ROWS = 5000  # SVM cost grows ~rows^2; grid-searched on a subsample


def load(target_csv: Path, target_col: str) -> pd.DataFrame:
    df = kr.load_dataset(kr.ROOT / "data/raw/tashkent_weather_2023-06-01_2026-01-01.csv", target_csv, target_col)
    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    return df


def models_and_grids(seed: int):
    return {
        "XGBoost": (XGBRegressor(random_state=seed, n_jobs=4, subsample=0.9),
                    {"n_estimators": [300, 800], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}),
        "SVM": (make_pipeline(StandardScaler(), SVR(kernel="rbf")),
                {"svr__C": [1, 10, 100], "svr__gamma": ["scale", 0.3]}),
        "RF": (RandomForestRegressor(random_state=seed, n_jobs=4),
               {"max_features": [3, 5, 8], "n_estimators": [300]}),
        "ANN": (make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), activation="relu", solver="adam",
                                                              learning_rate_init=0.05, batch_size=100, max_iter=300,
                                                              early_stopping=True, random_state=seed)), None),
        "PR2": (make_pipeline(PolynomialFeatures(2), LinearRegression()), None),
    }


def score(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    hi = y > HIGH_C
    err = p - y
    out = {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p),
           "error_range_C": np.percentile(err, 99.5) - np.percentile(err, 0.5),
           "n_high": int(hi.sum())}
    if hi.sum() > 10:
        out.update({"MAE_high": mean_absolute_error(y[hi], p[hi]),
                    "RMSE_high": mean_squared_error(y[hi], p[hi]) ** 0.5,
                    "R2_high": r2_score(y[hi], p[hi])})
    a, f = y > 55, p > 55
    if a.sum():
        out["recall_55"] = (a & f).sum() / a.sum()
        out["precision_55"] = (a & f).sum() / max(f.sum(), 1)
    return out


_BEST: dict = {}  # tuned once (first run), reused for later repeats to save time


def fit(name, model, grid, X, y, seed, key=None):
    if name == "SVM" and len(X) > SVM_MAX_ROWS:
        idx = np.random.default_rng(seed).choice(len(X), SVM_MAX_ROWS, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    if grid and key in _BEST:
        return model.set_params(**_BEST[key]).fit(X, y), _BEST[key]
    if grid:
        gs = GridSearchCV(model, grid, cv=KFold(5, shuffle=True, random_state=seed),
                          scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(X, y)
        if key is not None:
            _BEST[key] = gs.best_params_
        return gs.best_estimator_, gs.best_params_
    return model.fit(X, y), {}


def run(df: pd.DataFrame, protocol: str = "paper", repeats: int = 5, feature_sets=None) -> tuple[pd.DataFrame, dict]:
    """protocol='paper': random 70/30 x repeats.  protocol='time': train on
    first 80 %, test on last 20 % (one run)."""
    feature_sets = feature_sets or {"weather + solar": WEATHER_FEATURES + SOLAR_FEATURES}
    rows, kept = [], {}
    runs = range(repeats) if protocol == "paper" else [0]
    for r in runs:
        if protocol == "paper":
            tr, te = train_test_split(df, test_size=0.3, random_state=r)
        else:
            cut = int(len(df) * 0.8)
            tr, te = df.iloc[:cut], df.iloc[cut:]
        for fs_name, feats in feature_sets.items():
            for name, (model, grid) in models_and_grids(r).items():
                t0 = time.time()
                est, best = fit(name, model, grid, tr[feats], tr["target"], r, key=(fs_name, name))
                pred = est.predict(te[feats])
                rows.append({"protocol": protocol, "repeat": r, "features": fs_name, "model": name,
                             **score(te["target"], pred), "best_params": str(best), "seconds": time.time() - t0})
                if r == runs[-1]:
                    kept[(fs_name, name)] = (est, te.index, pred)
                print(protocol, r, fs_name, name, f"RMSE={rows[-1]['RMSE']:.3f}", flush=True)
    return pd.DataFrame(rows), kept


def empirical_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Daily-maximum comparisons, as rail-industry rules predict the daily max."""
    d = pd.DataFrame({"rail": df["target"].resample("D").max(), "air": df["air_temp_c"].resample("D").max()}).dropna()
    rows = []
    for name, pred in {"Hunt (1.5 x air max)": 1.5 * d["air"], "US rule (air max + 17 C)": d["air"] + 17.0}.items():
        rows.append({"model": name, **{k: v for k, v in score(d["rail"], pred).items() if not k.startswith(("recall", "precision"))}})
    return pd.DataFrame(rows)


def importance_by_range(est, X: pd.DataFrame, y: pd.Series, seed=0) -> pd.DataFrame:
    """Permutation importance within temperature ranges (the CheolJ README's
    'which features matter at different temperature ranges')."""
    from sklearn.inspection import permutation_importance

    out = {}
    for label, mask in {"< 20 C": y < 20, "20-40 C": (y >= 20) & (y <= 40), "> 40 C": y > 40}.items():
        if mask.sum() < 50:
            continue
        r = permutation_importance(est, X[mask], y[mask], n_repeats=5, random_state=seed, scoring="neg_mean_squared_error")
        out[label] = pd.Series(r.importances_mean, index=X.columns)
    imp = pd.DataFrame(out)
    return imp / imp.sum()
