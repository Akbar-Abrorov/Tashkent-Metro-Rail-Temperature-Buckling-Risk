"""
Tashkent rail temperature and speed-restriction risk, using the
locally-calibrated RailTemp/CNU model.

Run AFTER tools/railtemp_cnu/calibrate.py and calibrate_gain.py:
    python src/tashkent_risk.py            # simulate (4 track directions) + analyse
    python src/tashkent_risk.py --no-sim   # analyse cached simulations only

What it produces (outputs/):
  risk_by_summer.csv        hours/days above 55/60/65/70 C per summer & direction
  event_check.csv           default vs calibrated model on the reported events
  hot_days_default_vs_calibrated.csv
  plots/calibration_effect.png, plots/restriction_hours_by_month.png,
  plots/hot_day_profile.png
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "railtemp_cnu"))
WEATHER = ROOT / "data" / "raw" / "tashkent_weather_2023-06-01_2026-01-01.csv"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
AZIMUTHS = [0, 45, 90, 135]  # track direction: 0 = north-south, 90 = east-west
THRESHOLDS = [55, 60, 65, 70]
DEFAULT_CSV = PROC / "railtemp_cnu_baseline_2023-06-01_2026-01-01.csv"  # published settings, UIC60, az 90


def sim_path(az: int) -> Path:
    return PROC / f"railtemp_calibrated_R65_az{az}.csv"


def _simulate_one(az: int) -> str:
    from run_cnu import load_weather, simulate

    cal = json.loads((OUT / "calibration_tashkent.json").read_text())
    params = {**cal["simulate_params"], "azimuth_deg": float(az)}
    s = simulate(load_weather(WEATHER), quiet=True, **params)
    s.to_frame().to_csv(sim_path(az))
    return str(sim_path(az))


def load_series(path: Path, col: str = "rail_temp_cnu_c") -> pd.Series:
    s = pd.read_csv(path, index_col=0)[col]
    idx = pd.to_datetime(s.index)
    s.index = idx.tz_localize("Asia/Tashkent") if idx.tz is None else idx.tz_convert("Asia/Tashkent")
    return s


def load_air() -> pd.Series:
    w = pd.read_csv(WEATHER, index_col=0)
    a = w["air_temp_c"]
    a.index = pd.to_datetime(a.index, utc=True).tz_convert("Asia/Tashkent")
    return a


def risk_table(sims: dict[int, pd.Series]) -> pd.DataFrame:
    rows = []
    for az, s in sims.items():
        for year in sorted(set(s.index.year)):
            summer = s[(s.index >= f"{year}-06-01") & (s.index < f"{year}-09-01")]
            if len(summer) < 24 * 60:
                continue
            daily = summer.resample("D").max()
            row = {"azimuth_deg": az, "summer": year, "max_rail_c": summer.max()}
            for t in THRESHOLDS:
                row[f"hours_over_{t}"] = int((summer > t).sum())
                row[f"days_over_{t}"] = int((daily > t).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sim", action="store_true")
    args = ap.parse_args()
    PLOTS.mkdir(parents=True, exist_ok=True)

    if not args.no_sim:
        with ProcessPoolExecutor(max_workers=len(AZIMUTHS)) as ex:
            for p in ex.map(_simulate_one, AZIMUTHS):
                print("saved", p, flush=True)

    sims = {az: load_series(sim_path(az)) for az in AZIMUTHS}
    air = load_air()
    default = load_series(DEFAULT_CSV)

    # 1. risk per summer and track direction
    risk = risk_table(sims)
    risk.to_csv(OUT / "risk_by_summer.csv", index=False)
    print(risk.round(1).to_string(index=False))

    # 2. hot days: default vs calibrated (east-west track, az 90, = the default's direction)
    daily = pd.DataFrame({
        "air_max": air.resample("D").max(),
        "rail_max_default": default.resample("D").max(),
        "rail_max_calibrated": sims[90].resample("D").max(),
        "rail_max_calibrated_worst_direction": pd.concat(sims, axis=1).max(axis=1).resample("D").max(),
    }).dropna()
    summer_daily = daily[daily.index.month.isin([6, 7, 8])]
    summer_daily.to_csv(OUT / "hot_days_default_vs_calibrated.csv")

    # 3. event check: fit rail_max = a*air_max + b on summer days, evaluate at reported air temps
    events = [
        ("2026-07-15..17 (forecast air 40-43 C; metro: rails > 55 C)", 41.5, "> 55"),
        ("2026-07-19 (observed air 44.3 C; restriction in force)", 44.3, "> 55"),
        ("2022-07-22 (metro: rails reached 65 C; air approx. 40-42 C)", 41.0, "65"),
    ]
    rows = []
    for label, air_c, reported in events:
        row = {"event": label, "air_max_c": air_c, "reported_rail_c": reported}
        for col in ["rail_max_default", "rail_max_calibrated", "rail_max_calibrated_worst_direction"]:
            a, b = np.polyfit(summer_daily["air_max"], summer_daily[col], 1)
            row[col.replace("rail_max_", "model_") + "_c"] = round(a * air_c + b, 1)
        rows.append(row)
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "event_check.csv", index=False)
    print(ev.to_string(index=False))

    # plots
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(summer_daily["air_max"], summer_daily["rail_max_default"], s=10, alpha=0.5, label="Model as published (Korea settings)")
    ax.scatter(summer_daily["air_max"], summer_daily["rail_max_calibrated"], s=10, alpha=0.5, label="Model tuned for Tashkent (R65)")
    ax.axhspan(55, 70, color="red", alpha=0.08, label="Speed-restriction zone (55-70 C)")
    ax.scatter([41.5, 44.3], [55, 55], marker="^", s=80, color="black", label="Metro: rails > 55 C (Jul 2026)")
    ax.scatter([41.0], [65], marker="*", s=150, color="black", label="Metro: rails 65 C (22 Jul 2022)")
    ax.set_xlabel("Daily max air temperature (C)")
    ax.set_ylabel("Daily max rail temperature (C)")
    ax.set_title("Summer days, Tashkent 2023-2025: model vs metro reports")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "calibration_effect.png", dpi=150)

    s = sims[90]
    monthly = (s > 55).groupby([s.index.year, s.index.month]).sum()
    monthly = monthly[monthly > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly.plot.bar(ax=ax, color="tab:red")
    ax.set_xlabel("(year, month)")
    ax.set_ylabel("Hours with rail > 55 C")
    ax.set_title("Hours that would need a speed restriction (tuned model, east-west track)")
    fig.tight_layout()
    fig.savefig(PLOTS / "restriction_hours_by_month.png", dpi=150)

    hottest = summer_daily["air_max"].idxmax()
    day = slice(hottest, hottest + pd.Timedelta(hours=23))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(air[day].index.hour, air[day].values, label="Air", color="black", ls="--")
    ax.plot(default[day].index.hour, default[day].values, label="Rail, published settings", color="tab:gray")
    for az in AZIMUTHS:
        ax.plot(sims[az][day].index.hour, sims[az][day].values, label=f"Rail, tuned, track {az} deg")
    ax.axhline(55, color="red", ls="--", lw=1)
    ax.text(0.5, 55.5, "55 C: speed limit 60 -> 40 km/h", color="red", fontsize=8)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Temperature (C)")
    ax.set_title(f"Hottest day in the data: {hottest.date()}")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "hot_day_profile.png", dpi=150)
    print("plots saved to", PLOTS)


if __name__ == "__main__":
    main()
