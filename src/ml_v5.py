"""
Machine learning with a leakage-free, year-blocked design (v5).

Why a new version
-----------------
v4 had two sources of leakage:
  1. the target (physics model M2) was calibrated on the 2026 restriction
     days, and the ML models were then "validated" on the same 2026 days;
  2. random hour-level splits (Hong et al. 2021 protocol) put neighbouring,
     strongly autocorrelated hours in both train and test.

Design here
-----------
* Target: physics model M2-2022 = extended heat balance with parameters
  calibrated ONLY on the 2022 restriction days (weighted medians with the
  2022-only weights from calibrate_v4.py), hottest track direction,
  NASA POWER forcing, May-September.
* Train: 2022-2024.  Hyper-parameters: grid search with leave-one-year-out
  cross-validation inside 2022-2024 (GroupKFold by year); scaling inside
  the pipeline, so nothing is fitted on validation or test data.
* Test (never touched before the final evaluation): 2025 and 2026
  (2026 = May-August, satellite radiation ends 31 Aug), plus 2021 as an
  additional out-of-time year.
* Independent validation: the four reported 2026 restriction days were used
  neither for the physics calibration nor for ML training.
* Leakage demonstration: the same models scored on a random 70/30 hourly
  split of 2022-2024.
* Early warning: XGBoost (forecastable features only) trained on 2022-2024,
  driven by simulated forecasts for 2025 and 2026.

    python src/ml_v5.py
-> outputs/ml_v5_*.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import korean_recipe as kr  # noqa: E402
import rail_physics as rp  # noqa: E402

ROOT = rp.ROOT
OUT = ROOT / "outputs"
AZ = [0, 45, 90, 135]
WEATHER = ["air_temp_c", "rel_humidity_pct", "wind_speed_ms", "precip_mm", "cloud_pct"]
HONG = WEATHER + ["TSI", "sun_azimuth", "sun_altitude"]
SAT = HONG + ["ghi_wm2", "dni_wm2", "dhi_wm2"]
TRAIN_YEARS, TEST_YEARS = [2022, 2023, 2024], [2021, 2025, 2026]
REAL_2026 = ["2026-07-15", "2026-07-16", "2026-07-17", "2026-07-19"]


def wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w)[o]) / np.sum(w)
    return float(np.interp(q, cw, np.asarray(x)[o]))


def m2_2022_params() -> rp.Params:
    mc = pd.read_csv(OUT / "v4_mc_samples.csv")
    w = mc["w_2022"].to_numpy()
    p = {k: wq(mc[k].to_numpy(), w, 0.5) for k in ["absorptivity", "wind_factor", "deck_beta", "f_up"]}
    return rp.Params(**p, exclude_foot_base=True, extended=True, measured_sky=True)


def build() -> tuple[pd.DataFrame, rp.Params]:
    p = m2_2022_params()
    inputs = {az: rp.load_inputs_power(az) for az in AZ}
    target = pd.concat([rp.simulate_segments(inputs[az], p) for az in AZ], axis=1).max(axis=1)
    d = inputs[90].copy()
    d["target"] = target
    d.index = d.index.tz_localize("Asia/Tashkent")
    d = kr.add_sun_features(d).dropna(subset=SAT + ["target"])
    d["year"] = d.index.year
    return d, p


def grids():
    return {
        "XGBoost": (XGBRegressor(subsample=0.9, random_state=0, n_jobs=2),
                    {"n_estimators": [300, 800], "max_depth": [4, 6], "learning_rate": [0.05]}),
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=2),
                          {"max_features": [3, 5], "min_samples_leaf": [2, 5]}),
        "SVR": (Pipeline([("sc", StandardScaler()), ("m", SVR(gamma="scale", epsilon=0.1))]),
                {"m__C": [10, 100]}),
        "Neural network": (Pipeline([("sc", StandardScaler()),
                                     ("m", MLPRegressor(hidden_layer_sizes=(64,), activation="relu", solver="adam",
                                                        batch_size=100, max_iter=300, random_state=0))]),
                           {"m__learning_rate_init": [0.01, 0.05]}),
        "PR2": (Pipeline([("sc", StandardScaler()), ("pf", PolynomialFeatures(2)), ("m", Ridge(alpha=1.0))]), {}),
    }


def score(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    hi, a, f = y > 40, y > 55, p > 55
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2_over40": r2_score(y[hi], p[hi]) if hi.sum() > 2 else np.nan,
            "hours_over55": int(a.sum()),
            "recall_55": (a & f).sum() / a.sum() if a.sum() else np.nan,
            "precision_55": (a & f).sum() / f.sum() if f.sum() else np.nan}


def day_scores(y: pd.Series, p: pd.Series) -> dict:
    ty, tp = y.resample("D").max().dropna() > 55, p.resample("D").max().reindex(y.resample("D").max().dropna().index) > 55
    h = int((ty & tp).sum())
    return {"restriction_days": int(ty.sum()), "flagged_days": int(tp.sum()),
            "POD_day": h / ty.sum() if ty.sum() else np.nan, "FAR_day": (tp & ~ty).sum() / tp.sum() if tp.sum() else np.nan}


def simulated_forecast(df: pd.DataFrame, sd_air: float, rng) -> pd.DataFrame:
    f = df.copy()
    three = f.iloc[::3].copy()
    days = three.index.normalize()
    ud = days.unique()
    bias = pd.Series(rng.normal(0, sd_air * 0.8, len(ud)), index=ud)
    three["air_temp_c"] += bias.reindex(days).to_numpy() + rng.normal(0, sd_air * 0.6, len(three))
    three["cloud_pct"] = np.clip(three["cloud_pct"] + rng.normal(0, 18, len(three)), 0, 100)
    three["wind_speed_ms"] = np.clip(three["wind_speed_ms"] * (1 + rng.normal(0, 0.3, len(three))), 0, None)
    three["rel_humidity_pct"] = np.clip(three["rel_humidity_pct"] + rng.normal(0, 8, len(three)), 2, 100)
    for c in ["air_temp_c", "cloud_pct", "wind_speed_ms", "rel_humidity_pct"]:
        f[c] = three[c].reindex(f.index).interpolate(limit_direction="both")
    return f


def main() -> None:
    d, p = build()
    print("M2-2022 params:", {k: round(getattr(p, k), 3) for k in ["absorptivity", "wind_factor", "deck_beta", "f_up"]})
    tr = d[d.year.isin(TRAIN_YEARS)]
    tests = {y: d[d.year == y] for y in TEST_YEARS}
    cv = GroupKFold(n_splits=3)
    rows, days, real, leak, best = [], [], [], [], {}
    preds = {}
    for fs_name, feats in {"Weather only": WEATHER, "Hong et al. features": HONG, "+ satellite irradiance": SAT}.items():
        for name, (est, grid) in grids().items():
            if fs_name == "Weather only" and name != "XGBoost":
                continue
            gs = GridSearchCV(est, grid or {"m__alpha": [1.0]}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
            gs.fit(tr[feats], tr["target"], groups=tr["year"])
            m = gs.best_estimator_
            best[f"{fs_name} | {name}"] = {"params": gs.best_params_, "cv_rmse": -gs.best_score_}
            for y, te in tests.items():
                pr = pd.Series(m.predict(te[feats]), index=te.index)
                rows.append({"features": fs_name, "model": name, "test_year": y, **score(te["target"], pr)})
                days.append({"features": fs_name, "model": name, "test_year": y, **day_scores(te["target"], pr)})
                if y == 2026:
                    dm = pr.resample("D").max()
                    for dd in REAL_2026:
                        real.append({"features": fs_name, "model": name, "day": dd, "ml_max_c": round(float(dm.loc[dd]), 1),
                                     "physics_max_c": round(float(te["target"].resample("D").max().loc[dd]), 1),
                                     "flags": bool(dm.loc[dd] > 55)})
                    preds[f"{fs_name} | {name}"] = pr
            if fs_name != "Weather only":
                # leakage demonstration: random hourly split inside 2022-2024, same hyper-parameters
                a, b = train_test_split(tr, test_size=0.3, random_state=0)
                m2 = clone(gs.best_estimator_)
                m2.fit(a[feats], a["target"])
                r_rand = score(b["target"], m2.predict(b[feats]))["RMSE"]
                r_year = np.mean([r["RMSE"] for r in rows if r["features"] == fs_name and r["model"] == name and r["test_year"] in (2025, 2026)])
                leak.append({"features": fs_name, "model": name, "RMSE_random_split": r_rand, "RMSE_test_2025_2026_mean": r_year})
            if fs_name == "+ satellite irradiance" and name == "XGBoost":
                pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False).rename("importance").to_csv(OUT / "ml_v5_importance.csv")
            print(fs_name, name, best[f"{fs_name} | {name}"], flush=True)

    pd.DataFrame(rows).to_csv(OUT / "ml_v5_scores.csv", index=False)
    pd.DataFrame(days).to_csv(OUT / "ml_v5_day_scores.csv", index=False)
    pd.DataFrame(real).to_csv(OUT / "ml_v5_real_days.csv", index=False)
    pd.DataFrame(leak).to_csv(OUT / "ml_v5_leakage.csv", index=False)
    (OUT / "ml_v5_best_params.json").write_text(json.dumps(best, indent=2, default=str))
    keep = pd.DataFrame({"target": tests[2026]["target"], "air": tests[2026]["air_temp_c"],
                         "hong_xgb": preds["Hong et al. features | XGBoost"], "sat_xgb": preds["+ satellite irradiance | XGBoost"]})
    keep.to_csv(OUT / "ml_v5_pred_2026.csv")
    # physics M2-2022 on the reported days (independent of calibration)
    phys = {dd: round(float(d["target"].resample("D").max().loc[dd]), 1) for dd in REAL_2026 + ["2021-06-02", "2022-06-27", "2022-07-20", "2022-07-22"]}
    (OUT / "ml_v5_physics_m2_2022_days.json").write_text(json.dumps(phys, indent=2))

    # early warning with forecastable features (Hong set), trained 2022-2024
    gs = GridSearchCV(XGBRegressor(subsample=0.9, random_state=0, n_jobs=2), {"n_estimators": [300, 800], "max_depth": [4, 6]},
                      cv=cv, scoring="neg_root_mean_squared_error")
    gs.fit(tr[HONG], tr["target"], groups=tr["year"])
    m = gs.best_estimator_
    rng = np.random.default_rng(7)
    ew = []
    for y in [2025, 2026]:
        te = tests[y]
        truth = te["target"].resample("D").max().dropna() > 55
        for lead, sd in {"0 h": 1.0, "24 h": 1.6, "48 h": 2.0, "64 h": 2.3}.items():
            for rep in range(20):
                fc = simulated_forecast(te, sd, rng)
                pm = pd.Series(m.predict(fc[HONG]), index=te.index).resample("D").max().reindex(truth.index)
                for thr in [55.0, 53.0, 51.0]:
                    w = pm > thr
                    h = (w & truth).sum()
                    ew.append({"year": y, "lead": lead, "threshold": thr, "rep": rep, "restriction_days": int(truth.sum()),
                               "POD": h / truth.sum() if truth.sum() else np.nan, "FAR": (w & ~truth).sum() / w.sum() if w.sum() else np.nan,
                               "real_days_warned": int(sum(bool(w.loc[pd.Timestamp(dd, tz="Asia/Tashkent")]) for dd in REAL_2026)) if y == 2026 else np.nan})
    ew = pd.DataFrame(ew).groupby(["year", "lead", "threshold"], sort=False)[["restriction_days", "POD", "FAR", "real_days_warned"]].mean().reset_index()
    ew.to_csv(OUT / "ml_v5_early_warning.csv", index=False)

    # restricted hours: physics (M2, all events) vs the metro rule (05:00-18:00 on every restriction day)
    rail = pd.concat([pd.read_csv(ROOT / f"data/processed/rail_v4_R65_az{az}.csv", index_col=0, parse_dates=True)["rail_temp_c"] for az in AZ], axis=1).max(axis=1)
    hr = []
    for y, s in rail.groupby(rail.index.year):
        dd = int((s.resample("D").max() > 55).sum())
        hr.append({"summer": y, "hours_over55": int((s > 55).sum()), "restriction_days": dd, "rule_hours": dd * 13})
    pd.DataFrame(hr).to_csv(OUT / "ml_v5_restricted_hours.csv", index=False)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(days).round(2).to_string(index=False))
    print(pd.DataFrame(real).to_string(index=False))
    print(pd.DataFrame(leak).round(3).to_string(index=False))
    print(ew.round(2).to_string(index=False))
    print(pd.DataFrame(hr).to_string(index=False))
    print(phys)


if __name__ == "__main__":
    main()
