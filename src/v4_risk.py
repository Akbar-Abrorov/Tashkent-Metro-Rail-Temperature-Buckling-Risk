"""
Restriction risk with model v4 (calibrated on reported events, NASA POWER
inputs) for six summers 2021-2026, with uncertainty ranges and climate
scenarios.

    python src/v4_risk.py   (~10 min)
-> data/processed/rail_v4_R65_az{0,45,90,135}.csv (central settings)
   outputs/v4_risk_by_summer.csv, outputs/v4_climate.csv, outputs/v4_hours.csv
   outputs/plots/v4_risk_by_summer.png, outputs/plots/v4_climate.png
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
DRAWS = 40


def worst(inputs, p):
    return pd.concat([rp.simulate_segments(inputs[az], p) for az in AZ], axis=1).max(axis=1)


def per_summer(s: pd.Series) -> pd.DataFrame:
    d = s.resample("D").max()
    rows = []
    for y in sorted(set(d.index.year)):
        x = d[(d.index.year == y) & d.index.month.isin([5, 6, 7, 8, 9])].dropna()
        h = s[(s.index.year == y)]
        rows.append({"summer": y, "days_over_55": int((x > 55).sum()), "days_over_60": int((x > 60).sum()),
                     "days_over_65": int((x > 65).sum()), "hours_over_55": int((h > 55).sum()), "max_c": x.max()})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = json.loads((OUT / "v4_params.json").read_text())
    v4 = rp.Params(**cfg["params"])
    inputs = {az: rp.load_inputs_power(az) for az in AZ}
    for az in AZ:
        rp.simulate_segments(inputs[az], v4).rename("rail_temp_c").to_frame().to_csv(
            rp.ROOT / "data" / "processed" / f"rail_v4_R65_az{az}.csv")

    mc = pd.read_csv(OUT / "v4_mc_samples.csv")
    draws = mc.sample(DRAWS, weights="w_all", replace=True, random_state=11)
    tabs, clim = [], []
    for i, (_, r) in enumerate(draws.iterrows()):
        base = rp.Params(absorptivity=r.absorptivity, wind_factor=r.wind_factor, deck_beta=r.deck_beta, f_up=r.f_up,
                         exclude_foot_base=True, extended=True, measured_sky=True)
        for dT in [0.0, 1.0, 2.0]:
            t = per_summer(worst(inputs, rp.with_params(base, air_offset_c=dT)))
            t["draw"], t["warming_c"] = i, dT
            (tabs if dT == 0 else clim).append(t)
            if dT == 0:
                clim.append(t.copy())
        print("draw", i, flush=True)
    tabs, clim = pd.concat(tabs), pd.concat(clim)
    q = lambda g, c: pd.Series({"median": g[c].median(), "p05": g[c].quantile(0.05), "p95": g[c].quantile(0.95)})
    rows = []
    for y, g in tabs.groupby("summer"):
        row = {"summer": y}
        for c in ["days_over_55", "days_over_60", "days_over_65", "hours_over_55", "max_c"]:
            qq = q(g, c)
            row[c] = f"{qq['median']:.0f} ({qq['p05']:.0f}-{qq['p95']:.0f})" if c != "max_c" else f"{qq['median']:.1f} ({qq['p05']:.1f}-{qq['p95']:.1f})"
        rows.append(row)
    risk = pd.DataFrame(rows)
    risk.to_csv(OUT / "v4_risk_by_summer.csv", index=False)
    print(risk.to_string(index=False))

    avg = clim.groupby(["warming_c", "draw"])[["days_over_55", "days_over_60", "hours_over_55"]].mean().reset_index()
    cs = avg.groupby("warming_c").quantile([0.05, 0.5, 0.95]).drop(columns="draw").unstack()
    cs.columns = [f"{a}_p{int(b * 100):02d}" for a, b in cs.columns]
    cs.to_csv(OUT / "v4_climate.csv")
    print(cs.round(1).to_string())

    # hour-of-day profile of hours over 55 C (central v4, worst direction)
    s = worst(inputs, v4)
    hrs = pd.Series(s[s > 55].index.hour).value_counts().sort_index()
    hrs.rename("hours_over_55").to_csv(OUT / "v4_hours.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    med = tabs.groupby("summer")["days_over_55"].median()
    lo = tabs.groupby("summer")["days_over_55"].quantile(0.05)
    hi = tabs.groupby("summer")["days_over_55"].quantile(0.95)
    ax.errorbar(med.index, med, yerr=[med - lo, hi - med], fmt="o", capsize=5, color="tab:red")
    ax.annotate("ring line closed\nJun-Oct (track work)", (2025, med.loc[2025]), xytext=(2023.3, hi.max() * 0.95), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("summer (May-Sep)")
    ax.set_ylabel("days with rail > 55 C")
    ax.set_title("Model v4: speed-restriction days per summer (hottest track direction)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "v4_risk_by_summer.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for col, lab, c in [("days_over_55", "> 55 C (40 km/h)", "tab:orange"), ("days_over_60", "> 60 C (25 km/h)", "tab:red")]:
        m = cs[f"{col}_p50"]
        ax.errorbar(cs.index, m, yerr=[m - cs[f"{col}_p05"], cs[f"{col}_p95"] - m], marker="o", capsize=4, label=lab, color=c)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("summer air warming (C)")
    ax.set_ylabel("days per summer (2021-2026 average)")
    ax.set_title("Model v4: restriction days if summers get hotter")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "v4_climate.png", dpi=150)


if __name__ == "__main__":
    main()
