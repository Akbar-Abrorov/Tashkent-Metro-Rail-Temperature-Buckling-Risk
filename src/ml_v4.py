"""
Machine learning on model v4 with satellite features (NASA POWER), 2021-2026.

Target: v4 rail temperature on the hottest track direction (the segment
that decides a line-wide restriction).
Feature sets:
  * "Hong 2021": air temperature, humidity, wind, rainfall, cloud amount
    + TSI, solar azimuth, solar altitude (the Korean lab's own code)
  * "+ satellite sun": the same + measured GHI, direct (DNI) and diffuse sun
Split by time: train summers 2021-2024, validate 2025, test 2026
(May-Aug; 2026 sunlight data ends 31 Aug).
Also checks, day by day, whether each model flags the four REAL 2026
restriction days (15, 16, 17, 19 July).

    python src/ml_v4.py
-> outputs/ml_v4_scores.csv, outputs/ml_v4_real_days.csv, outputs/ml_v4_importance.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import korean_recipe as kr  # noqa: E402
import nasa_power  # noqa: E402

ROOT = kr.ROOT
OUT = ROOT / "outputs"
AZ = [0, 45, 90, 135]
HONG = ["air_temp_c", "rel_humidity_pct", "wind_speed_ms", "precip_mm", "cloud_pct", "TSI", "sun_azimuth", "sun_altitude"]
SAT = HONG + ["ghi_wm2", "dni_wm2", "dhi_wm2"]
REAL_DAYS = ["2026-07-15", "2026-07-16", "2026-07-17", "2026-07-19"]


def load() -> pd.DataFrame:
    d = nasa_power.summers(nasa_power.load(), months=(5, 6, 7, 8))
    rail = pd.concat([pd.read_csv(ROOT / f"data/processed/rail_v4_R65_az{az}.csv", index_col=0, parse_dates=True)["rail_temp_c"]
                      for az in AZ], axis=1).max(axis=1)
    rail.index = rail.index.tz_localize("Asia/Tashkent")
    d = d.join(rail.rename("target"), how="inner")
    return kr.add_sun_features(d).dropna(subset=SAT + ["target"])


def models():
    return {
        "XGBoost": XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.9, random_state=0, n_jobs=4),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_features=5, min_samples_leaf=2, random_state=0, n_jobs=4),
        "Neural net (MLP)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), learning_rate_init=0.01,
                                                                          batch_size=100, max_iter=400, early_stopping=True, random_state=0)),
    }


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    hi = y > 40
    a, f = y > 55, p > 55
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p),
            "RMSE_over40": mean_squared_error(y[hi], p[hi]) ** 0.5, "R2_over40": r2_score(y[hi], p[hi]),
            "hours_over55": int(a.sum()), "recall_55": (a & f).sum() / max(a.sum(), 1), "precision_55": (a & f).sum() / max(f.sum(), 1)}


def main() -> None:
    df = load()
    tr, va, te = df[df.index.year <= 2024], df[df.index.year == 2025], df[df.index.year == 2026]
    print("train", len(tr), "val", len(va), "test", len(te))
    rows, real, imp = [], [], None
    for fs_name, feats in {"Hong 2021 features": HONG, "+ satellite sun": SAT}.items():
        for name, m in models().items():
            m.fit(pd.concat([tr, va])[feats], pd.concat([tr, va])["target"])
            for part_name, part in [("validation 2025 (refit incl.)", va), ("test 2026", te)]:
                if part_name.startswith("validation"):
                    continue
                pred = pd.Series(m.predict(part[feats]), index=part.index)
                rows.append({"features": fs_name, "model": name, "period": part_name, **score(part["target"], pred)})
                dmax = pred.resample("D").max()
                for d in REAL_DAYS:
                    real.append({"features": fs_name, "model": name, "day": d, "predicted_max_c": round(dmax.loc[d], 1),
                                 "v4_physics_max_c": round(part["target"].resample("D").max().loc[d], 1),
                                 "flags_restriction": bool(dmax.loc[d] > 55)})
            if name == "XGBoost" and fs_name == "+ satellite sun":
                imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT / "ml_v4_scores.csv", index=False)
    rd = pd.DataFrame(real)
    rd.to_csv(OUT / "ml_v4_real_days.csv", index=False)
    imp.rename("importance").to_csv(OUT / "ml_v4_importance.csv")
    print(sc.round(3).to_string(index=False))
    print(rd.groupby(["features", "model"])["flags_restriction"].sum())
    print(imp.round(3))


if __name__ == "__main__":
    main()
