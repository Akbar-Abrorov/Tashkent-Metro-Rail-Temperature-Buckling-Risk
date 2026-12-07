"""
First check of the models against REAL reported events, driven by
NASA POWER satellite sunlight (CERES: direct, diffuse, global, sky longwave)
and MERRA-2 weather for the exact days Tashkent Metro restricted trains.

Models compared (all with the R65 rail):
  A  published CNU model (Hong et al. 2019 settings), measured direct sun
  B  model v3 (extended physics, settings tuned in physics_uncertainty.py on
     2023-25 station weather), formula sky
  C  model v3 with the MEASURED sky longwave instead of the formula
  D  model v3 ranges: 60 Monte Carlo settings drawn by weight (90 % range)

Note: v3 was tuned on different inputs (station weather + modelled sun,
2023-25), so 2021, 2022 and 2026 are an out-of-sample test of it.

    python src/event_validation.py
-> outputs/event_validation.csv, outputs/event_validation_summers.csv,
   outputs/plots/event_validation.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rail_physics as rp  # noqa: E402

OUT = rp.ROOT / "outputs"
AZ = [0, 45, 90, 135]
EVENTS = [  # date, what the metro reported
    ("2021-06-02", "restriction (30-35 km/h)", np.nan),
    ("2022-06-27", "restriction 12:00-18:00", np.nan),
    ("2022-07-20", "restriction (40 km/h)", np.nan),
    ("2022-07-22", "rail 65 C, 25 km/h", 65.0),
    ("2026-07-15", "rail > 55 C, 40 km/h", 55.0),
    ("2026-07-16", "restriction in force", np.nan),
    ("2026-07-17", "restriction in force", np.nan),
    ("2026-07-19", "restriction in force", np.nan),
]


def main() -> None:
    v3 = rp.Params(**json.loads((OUT / "physics_v3_params.json").read_text())["params"])
    models = {
        "A_published": rp.Params(),
        "B_v3": v3,
        "C_v3_measured_sky": rp.with_params(v3, measured_sky=True),
    }
    inputs = {az: rp.load_inputs_power(az) for az in AZ}
    sims = {(m, az): rp.simulate_segments(inputs[az], p) for m, p in models.items() for az in AZ}

    mc = pd.read_csv(OUT / "mc_samples.csv")
    draws = mc.sample(60, weights="weight", replace=True, random_state=3)
    mc_daily = []
    for _, r in draws.iterrows():
        p = rp.Params(absorptivity=r.absorptivity, wind_factor=r.wind_factor, deck_beta=r.deck_beta, f_up=r.f_up,
                      exclude_foot_base=True, extended=True, measured_sky=True)
        worst = pd.concat([rp.simulate_segments(inputs[az], p) for az in AZ], axis=1).max(axis=1)
        mc_daily.append(worst.resample("D").max())
    mc_daily = pd.concat(mc_daily, axis=1)

    air = inputs[90]["air_temp_c"].resample("D").max()
    ghi = inputs[90]["ghi_wm2"].resample("D").max()
    rows = []
    for day, what, reported in EVENTS:
        d = pd.Timestamp(day)
        row = {"date": day, "metro_reported": what, "air_max_c": round(air.get(d, np.nan), 1),
               "ghi_max_wm2": round(ghi.get(d, np.nan))}
        for m in models:
            daily = {az: sims[(m, az)].resample("D").max().get(d, np.nan) for az in AZ}
            row[f"{m}_ew_c"] = round(daily[90], 1)
            row[f"{m}_worst_dir_c"] = round(max(daily.values()), 1)
        q = mc_daily.loc[d].quantile([0.05, 0.5, 0.95]) if d in mc_daily.index else pd.Series([np.nan] * 3)
        row["D_v3_range_worst_dir_c"] = f"{q.iloc[1]:.1f} ({q.iloc[0]:.1f}-{q.iloc[2]:.1f})"
        row["v3_says_over_55"] = bool(row["C_v3_measured_sky_worst_dir_c"] > 55)
        rows.append(row)
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "event_validation.csv", index=False)
    print(ev.to_string(index=False))

    # whole summers: days over 55 C per year (worst direction), by model
    summ = []
    for m in models:
        worst = pd.concat([sims[(m, az)] for az in AZ], axis=1).max(axis=1).resample("D").max()
        for y in sorted(set(worst.index.year)):
            s = worst[(worst.index.year == y) & worst.index.month.isin([6, 7, 8])]
            summ.append({"model": m, "summer": y, "days_over_55": int((s > 55).sum()),
                         "days_over_60": int((s > 60).sum()), "max_rail_c": round(s.max(), 1)})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "event_validation_summers.csv", index=False)
    print(summ.pivot(index="summer", columns="model", values="days_over_55"))

    # plot the two best-documented events hour by hour
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, day, rep in [(axes[0], "2022-07-22", 65), (axes[1], "2026-07-15", 55)]:
        sl = slice(f"{day} 00:00", f"{day} 23:59")
        h = inputs[90].loc[sl].index.hour + 0.5
        ax.plot(h, inputs[90].loc[sl, "air_temp_c"], "k--", label="air (MERRA-2)")
        ax.plot(h, sims[("A_published", 90)].loc[sl], color="gray", label="published model")
        worst_c = pd.concat([sims[("C_v3_measured_sky", az)].loc[sl] for az in AZ], axis=1).max(axis=1)
        ax.plot(h, sims[("C_v3_measured_sky", 90)].loc[sl], color="tab:orange", label="v3, east-west")
        ax.plot(h, worst_c, color="tab:red", label="v3, hottest direction")
        ax.axhline(55, color="red", ls=":", lw=1)
        if rep == 65:
            ax.scatter([16], [65], marker="*", s=200, color="black", zorder=5, label="metro: 65 C (14-18 h)")
        else:
            ax.annotate("metro: rail > 55 C", (15, 55), xytext=(2, 58), fontsize=8)
        ax.set_title(day)
        ax.set_xlabel("hour (Tashkent)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("temperature (C)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Reported restriction days, NASA POWER satellite inputs")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "event_validation.png", dpi=150)


if __name__ == "__main__":
    main()
