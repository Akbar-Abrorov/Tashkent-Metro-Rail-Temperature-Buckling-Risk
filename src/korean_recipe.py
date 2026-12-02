"""
Stage 1 - reproduce the Korean team's ML recipe on Tashkent data.

The recipe comes from the CheolJ / AML course
(github.com/CheolJ/rail_temperature_prediction_amledu, handouts 2-3) that
goes with Hong, Park & Cho (2021):
  1. predict rail temperature from weather data only
  2. compare Support Vector Machine (SVM) and Random Forest (RF)
  3. test data normalization (StandardScaler / MinMaxScaler)
  4. add three "sun features" - TSI, sun azimuth, sun altitude - and compare
     every model with and without them
  5. score with MAE, RMSE and R^2

What we add for Tashkent:
  - XGBoost and a small neural network (MLP), as the teacher asked
  - a CHRONOLOGICAL 60/20/20 split (train / validation / test). The course
    used a random 70/30 split; with hourly weather that leaks information
    (the hour before and after a test hour are in training), so we split by
    time instead.
  - hot-hours metrics: error when rail >= 45 C, and how well each model
    flags the hours above the metro's 55 C speed-restriction threshold.

The target is the CALIBRATED RailTemp/CNU simulation for Tashkent
(tools/railtemp_cnu/calibrate.py), because no measured Tashkent rail
temperature exists yet. When measurements arrive, pass them as `target`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "cheolj"))
import feature_preprocessor as cheolj  # noqa: E402

LAT, LON = 41.2667, 69.2667
WEATHER_FEATURES = ["air_temp_c", "rel_humidity_pct", "wind_speed_ms", "pressure_hpa", "cloud_cover_okta"]
SUN_FEATURES = ["TSI", "sun_azimuth", "sun_altitude"]
RESTRICTION_C = 55.0
HOT_C = 45.0


def add_sun_features(df: pd.DataFrame) -> pd.DataFrame:
    """TSI, azimuth, altitude using the Korean team's own code.
    Their function needs UTC time (it is 5 h off if given Tashkent time)."""
    out = df.copy()
    utc = out.index.tz_convert("UTC").tz_localize(None)
    az_el = [cheolj.el_az_changer(t.to_pydatetime(), LAT, LON) for t in utc]
    out["sun_azimuth"] = [a for a, _ in az_el]
    out["sun_altitude"] = [e for _, e in az_el]
    out["TSI"] = [cheolj.TSI(t.to_pydatetime()) for t in utc]
    return out


def load_dataset(weather_csv: Path, target_csv: Path, target_col: str = "rail_temp_cnu_c") -> pd.DataFrame:
    w = pd.read_csv(weather_csv, index_col=0, parse_dates=True)
    w.index = pd.to_datetime(w.index, utc=True).tz_convert("Asia/Tashkent")
    t = pd.read_csv(target_csv, index_col=0, parse_dates=True)[target_col]
    t.index = pd.to_datetime(t.index)
    if t.index.tz is None:  # railtemp writes naive local time
        t.index = t.index.tz_localize("Asia/Tashkent")
    df = w.join(t.rename("target"), how="inner")
    df = add_sun_features(df)
    return df.dropna(subset=WEATHER_FEATURES + SUN_FEATURES + ["target"])


def chronological_split(df: pd.DataFrame, train=0.6, val=0.2):
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def make_models(seed: int = 0) -> dict:
    return {
        "SVM": SVR(C=10.0, epsilon=0.2, gamma="scale"),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                                colsample_bytree=0.9, random_state=seed, n_jobs=-1),
        "Neural net (MLP)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True,
                                         random_state=seed),
    }


SCALERS = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    hot = y_true >= HOT_C
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
        "RMSE_hot(>=45C)": mean_squared_error(y_true[hot], y_pred[hot]) ** 0.5 if hot.sum() > 5 else np.nan,
        "n_hot": int(hot.sum()),
    }
    actual, flagged = y_true > RESTRICTION_C, y_pred > RESTRICTION_C
    out["n_over_55"] = int(actual.sum())
    if actual.sum() > 0:
        out["recall_55"] = recall_score(actual, flagged, zero_division=0)
        out["precision_55"] = precision_score(actual, flagged, zero_division=0)
        out["F1_55"] = f1_score(actual, flagged, zero_division=0)
    return out


def fit_predict(model, scaler_name, Xtr, ytr, Xte):
    scaler = SCALERS[scaler_name]
    pipe = model if scaler is None else make_pipeline(scaler(), model)
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    return pipe, pipe.predict(Xte), time.time() - t0


def run_experiments(df: pd.DataFrame, eval_on: str = "val", svm_max_rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Every model x {weather only, weather + sun features} x {scalers}.
    SVM trains on the most recent `svm_max_rows` training rows (SVM training
    time grows with rows^2; that is also why the course found it weaker)."""
    tr, va, te = chronological_split(df)
    ev = va if eval_on == "val" else te
    rows = []
    for feat_name, feats in {"weather only": WEATHER_FEATURES, "weather + sun": WEATHER_FEATURES + SUN_FEATURES}.items():
        for model_name in make_models(seed):
            scalers = ["none", "standard", "minmax"] if model_name in ("SVM", "Random Forest") else ["standard"]
            for sc in scalers:
                model = make_models(seed)[model_name]
                trn = tr.iloc[-svm_max_rows:] if model_name == "SVM" else tr
                _, pred, secs = fit_predict(model, sc, trn[feats], trn["target"], ev[feats])
                rows.append({"features": feat_name, "model": model_name, "scaling": sc,
                             **metrics(ev["target"], pred), "train_seconds": secs})
    return pd.DataFrame(rows)
