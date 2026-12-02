"""
Step 2 of local tuning: fit one lumped "solar gain" factor.

calibrate.py shows that no physically plausible combination of the model's
own settings lifts hot-day rail temperatures to the 55-65 C the metro
reports. Something the model leaves out is adding heat in Tashkent - most
likely the hot concrete viaduct deck and surroundings radiating onto the
rail (the model treats the surroundings as being at air temperature),
plus diffuse/reflected sunlight (it only counts the direct beam).

This script keeps the best physical settings from calibrate.py and scales
the solar input by one factor G, found by bisection so that on days with
air max >= 41 C the mean daily rail max is 60 C (the centre of the 55-65 C
range the metro reported for 40-44 C days). G is a lumped correction fitted
to two reported events, NOT a measured property - it must be re-fitted
when real rail measurements exist.

Writes outputs/calibration_tashkent.json (used by run_cnu.py --calibrated).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import HOT_AIR_C, TARGET_C, WEATHER, summers  # noqa: E402
from run_cnu import PROJECT_ROOT, load_weather, simulate  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "calibration_tashkent.json"


def hot_day_mean(parts, params) -> tuple[float, pd.DataFrame]:
    rail = pd.concat([simulate(p, quiet=True, **params) for _, p in parts])
    air = pd.concat([p["air_temp_c"] for _, p in parts])
    daily = pd.DataFrame({"rail_max": rail.resample("D").max(), "air_max": air.resample("D").max()}).dropna()
    return daily.loc[daily["air_max"] >= HOT_AIR_C, "rail_max"].mean(), daily


def main() -> None:
    grid = pd.read_csv(PROJECT_ROOT / "outputs" / "calibration_grid.csv")
    best = grid.sort_values("hot_day_rail_max_mean", ascending=False).iloc[0]
    physical = {
        "solar_absorptivity": float(best["solar_absorptivity"]),
        "exclude_foot_base": bool(best["exclude_foot_base"]),
        "wind_factor": float(best["wind_factor"]),
        "solar_input": str(best["solar_input"]),
    }
    print("Best physical settings:", physical, "-> hot-day mean", round(best["hot_day_rail_max_mean"], 2))
    parts = list(summers(load_weather(WEATHER)))
    lo, hi = 1.0, 2.0
    history = []
    for _ in range(7):
        g = (lo + hi) / 2
        m, _ = hot_day_mean(parts, {**physical, "solar_gain": g})
        history.append({"solar_gain": g, "hot_day_rail_max_mean": m})
        print(f"G={g:.3f} -> hot-day mean rail max {m:.2f} C", flush=True)
        if m < TARGET_C:
            lo = g
        else:
            hi = g
    g = (lo + hi) / 2
    m, daily = hot_day_mean(parts, {**physical, "solar_gain": g})
    result = {
        "simulate_params": {**physical, "solar_gain": round(g, 4), "profile_name": "R65"},
        "target": f"mean daily rail max = {TARGET_C} C on days with air max >= {HOT_AIR_C} C",
        "achieved_hot_day_mean_c": round(m, 2),
        "hot_days": int((daily["air_max"] >= HOT_AIR_C).sum()),
        "summer_days_over_55": int((daily["rail_max"] > 55).sum()),
        "summer_days_over_65": int((daily["rail_max"] > 65).sum()),
        "summer_days_total": int(len(daily)),
        "best_physical_only_hot_day_mean_c": round(float(best["hot_day_rail_max_mean"]), 2),
        "bisection_history": history,
        "evidence": "data/events/tashkent_metro_heat_events.csv (2022-07-22: 65 C; 2026-07-15..19: >55 C at air 40-44 C)",
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
