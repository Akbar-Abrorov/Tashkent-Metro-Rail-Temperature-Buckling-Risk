"""
Day-ahead speed-restriction warning for Tashkent's elevated metro,
modelled on the Korean team's TSLAM pipeline (Hong et al. 2021):
  1. take a weather forecast (they web-crawled KMA forecasts: 3-hourly,
     up to 64 h ahead; Open Weather Map elsewhere)
  2. add solar azimuth / altitude / TSI
  3. predict rail temperature with the CNU-style XGBoost model
  4. flag the danger: here, "will the rail pass 55 C tomorrow?"

No archive of past Tashkent forecasts is available to us, so forecasts are
SIMULATED from the observed weather: values are taken every 3 hours (like
KMA/OWM) and given realistic errors that grow with lead time:
    air temperature : day bias + hourly noise, total sd 1.0 / 1.6 / 2.0 / 2.3 C
                      for lead 0 (nowcast) / 24 h / 48 h / 64 h
    cloud cover     : +/- 1.5 okta noise
    wind            : x (1 +/- 30 %)
then interpolated back to hourly. Truth = the tuned physical model (v3)
driven by the OBSERVED weather. The ML model is trained on 2023-2024 and
warnings are scored on summer 2025 (the test period).

Day-level scores: POD = share of restriction days that got a warning;
FAR = share of warnings that were false alarms. A warning threshold below
55 C (a safety margin) trades more false alarms for fewer misses.

    python src/early_warning.py
-> outputs/early_warning_scores.csv, outputs/plots/early_warning.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hong2021_replication as hr  # noqa: E402
import korean_recipe as kr  # noqa: E402

ROOT = kr.ROOT
LEADS = {"nowcast (observed weather)": 1.0, "24 h ahead": 1.6, "48 h ahead": 2.0, "64 h ahead": 2.3}
THRESHOLDS = [55.0, 53.0, 51.0]
FEATS = hr.WEATHER_FEATURES + hr.SOLAR_FEATURES


def simulated_forecast(df: pd.DataFrame, sd_air: float, rng) -> pd.DataFrame:
    f = df.copy()
    three = f.iloc[::3].copy()
    days = three.index.normalize()
    day_bias = pd.Series(rng.normal(0, sd_air * 0.8, len(days.unique())), index=days.unique())
    three["air_temp_c"] += day_bias.reindex(days).to_numpy() + rng.normal(0, sd_air * 0.6, len(three))
    three["cloud_cover_okta"] = np.clip(three["cloud_cover_okta"] + rng.normal(0, 1.5, len(three)), 0, 8)
    three["wind_speed_ms"] = np.clip(three["wind_speed_ms"] * (1 + rng.normal(0, 0.3, len(three))), 0, None)
    three["rel_humidity_pct"] = np.clip(three["rel_humidity_pct"] + rng.normal(0, 8, len(three)), 2, 100)
    for c in ["air_temp_c", "cloud_cover_okta", "wind_speed_ms", "rel_humidity_pct"]:
        f[c] = three[c].reindex(f.index).interpolate(limit_direction="both")
    return f


def main() -> None:
    df = hr.load(ROOT / "data/processed/rail_v3_R65_az90.csv", "rail_temp_c")
    train = df[df.index < "2025-01-01"]
    test = df[(df.index >= "2025-05-01") & (df.index < "2025-10-01")]
    model = XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.9, random_state=0, n_jobs=4)
    model.fit(train[FEATS], train["target"])
    truth_day = test["target"].resample("D").max() > 55
    rows = []
    rng = np.random.default_rng(7)
    example = {}
    for lead, sd in LEADS.items():
        for rep in range(20):  # 20 forecast realisations per lead time
            fc = simulated_forecast(test, sd, rng)
            pred = pd.Series(model.predict(fc[FEATS]), index=test.index)
            pmax = pred.resample("D").max()
            if rep == 0:
                example[lead] = pred
            for thr in THRESHOLDS:
                warn = pmax > thr
                hits = (warn & truth_day).sum()
                rows.append({"lead": lead, "air_temp_error_sd_c": sd, "warn_threshold_c": thr, "rep": rep,
                             "restriction_days": int(truth_day.sum()), "warnings": int(warn.sum()), "hits": int(hits),
                             "POD": hits / max(truth_day.sum(), 1), "FAR": (warn & ~truth_day).sum() / max(warn.sum(), 1),
                             "daily_max_MAE_c": (pmax - test["target"].resample("D").max()).abs().mean()})
    res = pd.DataFrame(rows)
    summ = res.groupby(["lead", "warn_threshold_c"], sort=False)[["restriction_days", "warnings", "POD", "FAR", "daily_max_MAE_c"]].mean().reset_index()
    summ.to_csv(ROOT / "outputs/early_warning_scores.csv", index=False)
    print(summ.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 4))
    wk = slice("2025-07-01", "2025-07-10")
    ax.plot(test["target"].loc[wk], "k", lw=2, label="truth (tuned physics, observed weather)")
    for lead in ["nowcast (observed weather)", "24 h ahead", "64 h ahead"]:
        ax.plot(example[lead].loc[wk], lw=1, label=f"ML prediction, {lead}")
    ax.axhline(55, color="red", ls="--", lw=1)
    ax.set_ylabel("Rail temperature (C)")
    ax.set_title("Early warning: predicted rail temperature from (simulated) forecasts, July 2025")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/plots/early_warning.png", dpi=150)


if __name__ == "__main__":
    main()
