"""
Physics-based local tuning WITH uncertainty, and climate scenarios.

Replaces the single lumped factor (solar gain 1.26, model v2) with the
extended physics in rail_physics.py (diffuse light + hot deck + cold sky),
whose uncertain settings are sampled within physically plausible ranges
(Monte Carlo, like railtemp's own Montecarlo module but ~300x faster):

    absorptivity   U(0.80, 0.95)   weathered rail steel
    wind_factor    U(0.50, 1.00)   rail-level wind / 10 m station wind
    deck_beta      U(0.00, 0.035)  deck surface excess over air, K per W/m2
                                   (0.02 -> deck ~18 C above air at 900 W/m2)
    f_up           U(0.40, 0.60)   share of rail surface seeing the sky

Each sample is weighted by how well it matches what Tashkent Metro reported
(hot days with air >= 41 C -> rail max around 60 C; we use a Gaussian
weight with sd 3 C because the reports are approximate). The weighted
samples give a RANGE for every result instead of one number.

    python src/physics_uncertainty.py   (~5 min)
Outputs: outputs/mc_samples.csv, outputs/mc_summary.csv,
         outputs/climate_scenarios.csv, outputs/physics_v3_params.json,
         data/processed/rail_v3_R65_az{0,45,90,135}.csv,
         outputs/plots/mc_posterior.png, outputs/plots/climate_scenarios.png
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rail_physics as rp  # noqa: E402

OUT = rp.ROOT / "outputs"
N = 400
TARGET_C, SD_C = 60.0, 3.0
AZIMUTHS = [0, 45, 90, 135]
SCENARIOS = [0.0, 1.0, 2.0]


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return np.interp(q, cw, np.asarray(x)[o])


def main() -> None:
    rng = np.random.default_rng(42)
    inputs = {az: rp.load_inputs(az) for az in AZIMUTHS}
    air = inputs[90]["air_temp_c"]
    rows = []
    for i in range(N):
        p = rp.Params(absorptivity=rng.uniform(0.80, 0.95), wind_factor=rng.uniform(0.5, 1.0),
                      deck_beta=rng.uniform(0.0, 0.035), f_up=rng.uniform(0.4, 0.6),
                      exclude_foot_base=True, extended=True)
        st = rp.hot_day_stats(rp.simulate(inputs[90], p), air)
        rows.append({**{k: v for k, v in asdict(p).items() if k in ("absorptivity", "wind_factor", "deck_beta", "f_up")}, **st})
        if i % 50 == 0:
            print(i, flush=True)
    mc = pd.DataFrame(rows)
    mc["weight"] = np.exp(-0.5 * ((mc["hot_day_rail_max_mean"] - TARGET_C) / SD_C) ** 2)
    mc.to_csv(OUT / "mc_samples.csv", index=False)
    w = mc["weight"].to_numpy()

    summ = []
    for col in ["hot_day_rail_max_mean", "max_rail", "days_over_55_per_summer", "days_over_60_per_summer",
                "days_over_65_per_summer", "absorptivity", "wind_factor", "deck_beta", "f_up"]:
        summ.append({"quantity": col, "prior_median": mc[col].median(),
                     "tuned_p05": wquantile(mc[col], w, 0.05), "tuned_median": wquantile(mc[col], w, 0.5),
                     "tuned_p95": wquantile(mc[col], w, 0.95)})
    summ = pd.DataFrame(summ)
    summ["effective_samples"] = w.sum() ** 2 / (w ** 2).sum()
    summ.to_csv(OUT / "mc_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    # central "v3" model: posterior-median parameters
    med = {k: float(summ.set_index("quantity").loc[k, "tuned_median"]) for k in ["absorptivity", "wind_factor", "deck_beta", "f_up"]}
    v3 = rp.Params(**med, exclude_foot_base=True, extended=True)
    (OUT / "physics_v3_params.json").write_text(json.dumps({"params": asdict(v3),
        "note": "posterior-median settings of the extended physics model (src/physics_uncertainty.py)",
        "hot_day_rail_max_mean": rp.hot_day_stats(rp.simulate(inputs[90], v3), air)["hot_day_rail_max_mean"]}, indent=2))
    for az in AZIMUTHS:
        rp.simulate(inputs[az], v3).rename("rail_temp_c").to_frame().to_csv(rp.ROOT / "data" / "processed" / f"rail_v3_R65_az{az}.csv")

    # climate scenarios: +0/+1/+2 C on air (deck follows air), using 60 weighted samples
    top = mc.sample(60, weights="weight", replace=True, random_state=1)
    clim = []
    for dT in SCENARIOS:
        for _, r in top.iterrows():
            p = rp.Params(absorptivity=r.absorptivity, wind_factor=r.wind_factor, deck_beta=r.deck_beta, f_up=r.f_up,
                          exclude_foot_base=True, extended=True, air_offset_c=dT)
            st = rp.hot_day_stats(rp.simulate(inputs[90], p), air + dT)
            clim.append({"air_warming_c": dT, **st})
    clim = pd.DataFrame(clim)
    cs = clim.groupby("air_warming_c").quantile([0.05, 0.5, 0.95]).unstack()
    cs.columns = [f"{a}_p{int(b * 100):02d}" for a, b in cs.columns]
    cs.to_csv(OUT / "climate_scenarios.csv")
    print(cs[[c for c in cs.columns if c.startswith("days_over")]].round(1).to_string())

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(mc["hot_day_rail_max_mean"], bins=30, color="lightgray", label="all plausible settings")
    axes[0].hist(mc["hot_day_rail_max_mean"], bins=30, weights=w * len(w) / w.sum(), alpha=0.7, label="weighted by metro reports")
    axes[0].axvline(47.8, color="k", ls=":", label="published model (47.8 C)")
    axes[0].axvline(60, color="red", ls="--", label="reported ~60 C")
    axes[0].set_xlabel("Mean daily rail max on air >= 41 C days (C)")
    axes[0].legend(fontsize=7)
    axes[1].hist(mc["days_over_55_per_summer"], bins=30, weights=w, color="tab:red", alpha=0.7)
    axes[1].set_xlabel("Days per summer with rail > 55 C (tuned)")
    for ax in axes:
        ax.set_ylabel("samples")
    fig.suptitle("Extended physics, Monte Carlo over plausible settings")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "mc_posterior.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for col, lab, c in [("days_over_55_per_summer", "> 55 C (40 km/h)", "tab:orange"),
                        ("days_over_60_per_summer", "> 60 C (25 km/h)", "tab:red"),
                        ("days_over_65_per_summer", "> 65 C", "darkred")]:
        med_ = cs[f"{col}_p50"]
        ax.errorbar(cs.index, med_, yerr=[med_ - cs[f"{col}_p05"], cs[f"{col}_p95"] - med_], marker="o", capsize=4, label=lab, color=c)
    ax.set_xlabel("Summer air temperature increase (C)")
    ax.set_ylabel("Days per summer")
    ax.set_xticks(SCENARIOS)
    ax.set_title("Speed-restriction days if summers get hotter")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "climate_scenarios.png", dpi=150)


if __name__ == "__main__":
    main()
