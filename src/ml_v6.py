"""
Machine learning on the v6 physical target, with a leakage-free, year-blocked
design and statistical tests (v6).

Target   M1-2022: v6 heat balance (R65 rail, slab deck model, deck-reflected
         short-wave, geometric F_up) with parameters set to the weighted
         medians of the 2022-only calibration (outputs/v6_params.json);
         hottest of four track directions; NASA POWER forcing, May-September.
Train    2022-2024. Hyper-parameters by leave-one-year-out CV (GroupKFold by
         year); scaling inside the pipeline.
Test     2021, 2025, 2026 (2026: May-August).
Added in v6
  * five random seeds for the stochastic models (XGBoost, random forest, MLP);
  * 95 % confidence intervals of the test RMSE by a moving-block bootstrap
    over days (block = 5 days, 1000 resamples);
  * Diebold-Mariano tests on daily mean squared-error differentials with a
    Newey-West variance (lag 5), two-sided normal p-values;
  * empirical baselines: T_rail = 1.5 T_air (Hunt) and T_rail = T_air + 17 C.

    python src/ml_v6.py <target_csv> <out_dir>
"""
from __future__ import annotations

import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import korean_recipe as kr  # noqa: E402
import rail_physics as rp  # noqa: E402

AZ = [0, 45, 90, 135]
WEATHER = ["air_temp_c", "rel_humidity_pct", "wind_speed_ms", "precip_mm", "cloud_pct"]
HONG = WEATHER + ["TSI", "sun_azimuth", "sun_altitude"]
SAT = HONG + ["ghi_wm2", "dni_wm2", "dhi_wm2"]
FEATS = {"Weather only": WEATHER, "Hong et al. features": HONG, "+ satellite irradiance": SAT}
TRAIN_YEARS, TEST_YEARS = [2022, 2023, 2024], [2021, 2025, 2026]
REAL_2026 = ["2026-07-15", "2026-07-16", "2026-07-17", "2026-07-19"]
SEEDS = [0, 1, 2, 3, 4]


def build(target_csv: Path) -> pd.DataFrame:
    t = pd.read_csv(target_csv, index_col=0, parse_dates=True)
    d = rp.load_inputs_power(90).copy()
    d["target"] = t["hot"].reindex(d.index)
    d.index = d.index.tz_localize("Asia/Tashkent")
    d = kr.add_sun_features(d).dropna(subset=SAT + ["target"])
    d["year"] = d.index.year
    return d


def models(seed: int = 0):
    return {
        "XGBoost": (XGBRegressor(subsample=0.9, random_state=seed, n_jobs=2),
                    {"n_estimators": [300, 800], "max_depth": [4, 6], "learning_rate": [0.05]}),
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=2),
                          {"max_features": [3, 5], "min_samples_leaf": [2, 5]}),
        "SVR": (Pipeline([("sc", StandardScaler()), ("m", SVR(gamma="scale", epsilon=0.1))]), {"m__C": [10, 100]}),
        "Neural network": (Pipeline([("sc", StandardScaler()),
                                     ("m", MLPRegressor(hidden_layer_sizes=(64,), batch_size=100, max_iter=300,
                                                        random_state=seed))]),
                           {"m__learning_rate_init": [0.01, 0.05]}),
        "PR2": (Pipeline([("sc", StandardScaler()), ("pf", PolynomialFeatures(2)), ("m", Ridge(alpha=1.0))]),
                {"m__alpha": [1.0]}),
    }


STOCHASTIC = {"XGBoost": "random_state", "Random forest": "random_state", "Neural network": "m__random_state"}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def block_boot_rmse(y: pd.Series, p: pd.Series, block=5, n=1000, seed=0):
    """Moving-block bootstrap over days; returns the 2.5 and 97.5 % RMSE quantiles."""
    se = ((y - p) ** 2).groupby(y.index.normalize()).agg(["sum", "count"])
    s, c = se["sum"].to_numpy(), se["count"].to_numpy()
    nd = len(s)
    rng = np.random.default_rng(seed)
    starts = np.arange(nd - block + 1)
    k = int(np.ceil(nd / block))
    out = np.empty(n)
    for i in range(n):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)[None, :]).ravel()[:nd]
        out[i] = np.sqrt(s[idx].sum() / c[idx].sum())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def diebold_mariano(y: pd.Series, p1: pd.Series, p2: pd.Series, lag=5):
    """DM test on daily mean squared-error differentials (model 1 minus model 2), Newey-West variance."""
    d = ((y - p1) ** 2 - (y - p2) ** 2).groupby(y.index.normalize()).mean().to_numpy()
    n, m = len(d), d.mean()
    e = d - m
    v = (e @ e) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    stat = m / np.sqrt(v / n)
    pval = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
    return float(stat), float(pval), float(m)


def main(target_csv: str, out_dir: str) -> None:
    out = Path(out_dir)
    d = build(Path(target_csv))
    tr = d[d.year.isin(TRAIN_YEARS)]
    tests = {y: d[d.year == y] for y in TEST_YEARS}
    cv = GroupKFold(n_splits=3)
    rows, leak, best, preds, real = [], [], {}, {}, []

    # empirical baselines
    for name, f in {"Baseline 1.5 x T_air": lambda x: 1.5 * x, "Baseline T_air + 17 C": lambda x: x + 17.0}.items():
        for y, te in tests.items():
            pr = pd.Series(f(te["air_temp_c"].to_numpy()), index=te.index)
            lo, hi = block_boot_rmse(te["target"], pr)
            rows.append({"features": "air only", "model": name, "test_year": y, "seed": "-",
                         "RMSE": rmse(te["target"], pr), "RMSE_lo": lo, "RMSE_hi": hi,
                         "MAE": float(np.mean(np.abs(te["target"] - pr)))})
            preds[("air only", name, y)] = pr

    for fs, feats in FEATS.items():
        for name, (est, grid) in models(0).items():
            if fs == "Weather only" and name != "XGBoost":
                continue
            gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
            gs.fit(tr[feats], tr["target"], groups=tr["year"])
            best[f"{fs} | {name}"] = {"params": gs.best_params_, "cv_rmse": -gs.best_score_}
            seeds = SEEDS if name in STOCHASTIC else [0]
            per_seed = {}
            for s in seeds:
                m = clone(gs.best_estimator_)
                if name in STOCHASTIC:
                    m.set_params(**{STOCHASTIC[name]: s})
                m.fit(tr[feats], tr["target"])
                for y, te in tests.items():
                    pr = pd.Series(m.predict(te[feats]), index=te.index)
                    per_seed[(s, y)] = pr
                    lo, hi = block_boot_rmse(te["target"], pr, seed=s)
                    rows.append({"features": fs, "model": name, "test_year": y, "seed": s,
                                 "RMSE": rmse(te["target"], pr), "RMSE_lo": lo, "RMSE_hi": hi,
                                 "MAE": float(np.mean(np.abs(te["target"] - pr)))})
                if s == 0 and fs == "+ satellite irradiance" and name == "XGBoost":
                    pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False) \
                        .rename("importance").to_csv(out / "ml_v6_importance.csv")
            for y in TEST_YEARS:
                preds[(fs, name, y)] = per_seed[(0, y)]
            dm26 = per_seed[(0, 2026)].resample("D").max()
            for dd in REAL_2026:
                real.append({"features": fs, "model": name, "day": dd, "ml_max_c": round(float(dm26.loc[dd]), 1),
                             "physics_max_c": round(float(tests[2026]["target"].resample("D").max().loc[dd]), 1)})
            if fs != "Weather only":
                a, b = train_test_split(tr, test_size=0.3, random_state=0)
                m2 = clone(gs.best_estimator_).fit(a[feats], a["target"])
                leak.append({"features": fs, "model": name, "RMSE_random_split": rmse(b["target"], m2.predict(b[feats])),
                             "RMSE_test_2025_2026_mean": np.mean([rmse(tests[y]["target"], preds[(fs, name, y)])
                                                                  for y in (2025, 2026)])})
            print(fs, name, best[f"{fs} | {name}"], flush=True)

    sc = pd.DataFrame(rows)
    sc.to_csv(out / "ml_v6_scores_by_seed.csv", index=False)
    summ = sc.groupby(["features", "model", "test_year"], sort=False).agg(
        RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"), RMSE_lo=("RMSE_lo", "mean"), RMSE_hi=("RMSE_hi", "mean"),
        MAE_mean=("MAE", "mean"), n_seeds=("RMSE", "size")).reset_index()
    summ.to_csv(out / "ml_v6_scores.csv", index=False)
    pd.DataFrame(leak).to_csv(out / "ml_v6_leakage.csv", index=False)
    pd.DataFrame(real).to_csv(out / "ml_v6_real_days.csv", index=False)
    (out / "ml_v6_best_params.json").write_text(json.dumps(best, indent=2, default=str))

    pairs = [(("+ satellite irradiance", "SVR"), ("+ satellite irradiance", "XGBoost")),
             (("Hong et al. features", "XGBoost"), ("+ satellite irradiance", "XGBoost")),
             (("Weather only", "XGBoost"), ("Hong et al. features", "XGBoost")),
             (("air only", "Baseline T_air + 17 C"), ("Weather only", "XGBoost")),
             (("Hong et al. features", "SVR"), ("Hong et al. features", "XGBoost"))]
    dm = []
    for a, b in pairs:
        for y in TEST_YEARS:
            stat, pv, md = diebold_mariano(tests[y]["target"], preds[(*a, y)], preds[(*b, y)])
            dm.append({"model_1": " | ".join(a), "model_2": " | ".join(b), "test_year": y,
                       "mean_daily_loss_diff": md, "DM_stat": stat, "p_value": pv})
    pd.DataFrame(dm).to_csv(out / "ml_v6_diebold_mariano.csv", index=False)
    pd.DataFrame({"target": tests[2026]["target"], "air": tests[2026]["air_temp_c"],
                  "hong_xgb": preds[("Hong et al. features", "XGBoost", 2026)],
                  "sat_xgb": preds[("+ satellite irradiance", "XGBoost", 2026)],
                  "sat_svr": preds[("+ satellite irradiance", "SVR", 2026)]}).to_csv(out / "ml_v6_pred_2026.csv")

    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print(pd.DataFrame(leak).round(3).to_string(index=False))
    print(pd.DataFrame(dm).round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
