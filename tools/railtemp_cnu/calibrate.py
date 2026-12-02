"""
Local tuning (calibration) of the RailTemp/CNU physical model for Tashkent.

THE PROBLEM IT SOLVES
With its default (Korea-derived) settings the model never puts Tashkent's
rails above ~51 C, even on 42-43 C days. But Tashkent Metro itself reports
rails above +55 C on hot days (July 2026: air 40-44 C) and +65 C on
22 July 2022 (data/events/tashkent_metro_heat_events.csv). So the
off-the-shelf model under-predicts the exact range that triggers speed
restrictions.

WHAT IT DOES
Runs the model over the three summers we have weather for (Jun-Aug 2023,
2024, 2025) for a grid of physically plausible settings:
  - solar absorptivity of the rail steel (0.80 / 0.90 / 0.95; weathered rail
    steel is usually 0.8-0.95)
  - whether the underside of the foot counts as cooled surface (it sits on
    pads/sleepers)
  - wind at rail level = station wind x 1.0 or x 0.6 (10 m mast -> deck)
  - solar input: direct beam (DNI) or global (GHI, as in the CNU papers)
and scores each setting against what the metro reported: on days with air
max >= 41 C, the daily rail max should be in the 55-70 C band the metro
describes, with ~60 C as the centre.

Run with the same Python that has railtemp installed:
    python tools/railtemp_cnu/calibrate.py
Writes outputs/calibration_grid.csv.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cnu import PROJECT_ROOT, load_weather, simulate  # noqa: E402

WEATHER = PROJECT_ROOT / "data" / "raw" / "tashkent_weather_2023-06-01_2026-01-01.csv"
OUT = PROJECT_ROOT / "outputs" / "calibration_grid.csv"
HOT_AIR_C = 41.0
TARGET_C = 60.0
BAND = (55.0, 70.0)

GRID = {
    "solar_absorptivity": [0.80, 0.90, 0.95],
    "exclude_foot_base": [False, True],
    "wind_factor": [1.0, 0.6],
    "solar_input": ["dni", "ghi"],
}


def summers(df: pd.DataFrame):
    for y in sorted(set(df.index.year)):
        part = df[(df.index >= f"{y}-06-01") & (df.index < f"{y}-09-01")]
        if len(part) > 24 * 30:
            yield y, part


def main() -> None:
    df = load_weather(WEATHER)
    parts = list(summers(df))
    rows = []
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID.keys(), values))
        sims = [simulate(p, quiet=True, **params) for _, p in parts]
        rail = pd.concat(sims)
        air = pd.concat([p["air_temp_c"] for _, p in parts])
        daily = pd.DataFrame({"rail_max": rail.resample("D").max(), "air_max": air.resample("D").max()}).dropna()
        hot = daily[daily["air_max"] >= HOT_AIR_C]
        row = {
            **params,
            "n_hot_days": len(hot),
            "hot_day_rail_max_mean": hot["rail_max"].mean(),
            "hot_day_rail_max_min": hot["rail_max"].min(),
            "hot_day_rail_max_max": hot["rail_max"].max(),
            "share_hot_days_in_band": hot["rail_max"].between(*BAND).mean(),
            "summer_days_over_55": int((daily["rail_max"] > 55).sum()),
            "summer_days_over_65": int((daily["rail_max"] > 65).sum()),
            "max_rail_minus_air_c": (daily["rail_max"] - daily["air_max"]).max(),
        }
        row["score_abs_error_to_60"] = abs(row["hot_day_rail_max_mean"] - TARGET_C)
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out = pd.DataFrame(rows).sort_values("score_abs_error_to_60")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nSaved {OUT}\n", out.head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
