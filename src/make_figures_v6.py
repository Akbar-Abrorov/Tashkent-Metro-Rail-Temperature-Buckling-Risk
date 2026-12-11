"""Figures for the v6 paper. Reads the CSV outputs in RES and writes PNG figures to RES.

    python src/make_figures_v6.py [results_dir] [figure ...]     (default results_dir: outputs/v6)
Figures: diurnal events posterior risk map ml warning
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "outputs" / "v6"
CACHE = RES / "intermediate" if (RES / "intermediate").exists() else RES / ".cache"
RAIL, DECK, AIR, GREY = "#f47230", "#257de0", "#6b6b6b", "#b5b5b5"
W_FULL = 6.3


def style():
    mpl.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left", "pdf.fonttype": 42})


def letter(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w)[o]) / np.sum(w)
    return float(np.interp(q, cw, np.asarray(x)[o]))


def fig_diurnal():
    d = pd.read_csv(RES / "v6_diurnal_2022-07-20_22.csv", index_col=0, parse_dates=True)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W_FULL, 3.9), sharex=True, gridspec_kw={"height_ratios": [1, 2.6], "hspace": 0.12})
    a1.fill_between(d.index, d.ghi, color="#f2c14e", alpha=0.6, lw=0)
    a1.set_ylabel("GHI\n(W m$^{-2}$)")
    a1.set_title("20–22 July 2022: the rail peaks about 20 °C above the air")
    for c, lab, col in (("deck", "Deck surface (slab model)", DECK), ("rail", "Rail, hottest direction", RAIL)):
        a2.fill_between(d.index, d[f"{c}_lo"], d[f"{c}_hi"], color=col, alpha=0.22, lw=0)
        a2.plot(d.index, d[f"{c}_med"], color=col, lw=1.6, label=lab)
    a2.plot(d.index, d.air, color=AIR, lw=1.2, ls="--", label="Air (NASA POWER)")
    a2.axhline(55, color="k", lw=0.7, ls=":")
    a2.text(pd.Timestamp("2022-07-21 01:00"), 55.8, "55 °C limit", fontsize=8, ha="center", va="bottom")
    a2.scatter([pd.Timestamp("2022-07-22 14:00")], [65], marker="D", s=22, color="k", zorder=5, label="Reported 65 °C (22 July)")
    a2.set_ylabel("Temperature (°C)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8, handlelength=1.5, columnspacing=1.0)
    a2.set_ylim(15, 78)
    a2.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b\n%H:%M"))
    letter(a1, "a"); letter(a2, "b")
    # Methods:
    # 1. NASA POWER hourly forcing (air temperature, all-sky GHI/DNI/DHI, 10-m wind, downward long-wave), Tashkent, 14-22 July 2022 (6-day spin-up).
    # 2. Deck: 1-D implicit finite-difference concrete slab (0.25 m, 10 layers); rail: lumped R65 heat balance with deck-reflected short-wave.
    # 3. Lines: median of 1000 posterior parameter draws (all-July calibration); bands: 5-95 % range across draws.
    # 4. Rail = hottest of four track directions (0, 45, 90, 135 deg) at each hour.
    return fig, "fig_v6_diurnal.png"


def fig_events():
    e = pd.read_csv(RES / "v6_event_predictions.csv")
    fig, ax = plt.subplots(figsize=(W_FULL, 2.9))
    x = np.arange(len(e))
    ax.axhspan(20, 55, color="#eeeeee", lw=0, zorder=0)
    ax.axhline(55, color="k", lw=0.7, ls=":")
    for off, (pre, col, lab) in zip((-0.13, 0.13), (("in", DECK, "Calibrated on all July days (in-sample)"),
                                                     ("oos", RAIL, "Calibrated without this year (out-of-sample)"))):
        ax.errorbar(x + off, e[f"{pre}_med"], yerr=[e[f"{pre}_med"] - e[f"{pre}_lo"], e[f"{pre}_hi"] - e[f"{pre}_med"]],
                    fmt="o", ms=4, color=col, capsize=2, lw=1, label=lab)
    ax.scatter([x[e.day.eq("2022-07-22")][0] + 0.32], [65], marker="D", s=22, color="k", label="Reported 65 °C", zorder=5)
    ax.set_xticks(x, [pd.Timestamp(d).strftime("%d %b\n%Y") + ("*" if r.startswith("June") else "") for d, r in zip(e.day, e.role)])
    ax.set_ylabel("Daily maximum rail\ntemperature (°C)")
    ax.set_ylim(48, 71)
    ax.text(-0.4, 49, "* June days: not used in calibration", fontsize=8)
    ax.set_title("July restriction days exceed 55 °C out of sample; June days are borderline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=8, ncol=2, handletextpad=0.3, columnspacing=1.0)
    # Methods:
    # 1. 5000 uniform random prior samples of (alpha, f_w, alpha_c); v6 model run for each reported restriction day.
    # 2. Likelihood: logistic P(T_max > 55 C) on the six July days and a Gaussian on the 65 C reading (tau = 4 C).
    # 3. In-sample: weights from all July days. Out-of-sample: 2022 days predicted with 2026-only weights and vice versa;
    #    June days are never in the likelihood. Points: weighted median; bars: weighted 5-95 % interval.
    return fig, "fig_v6_events.png"


def fig_posterior():
    S = pd.read_csv(CACHE / "v6_mc_event_max_full.csv")
    W = pd.read_csv(CACHE / "v6_weights.csv")["all July (base)"].to_numpy()
    names = [("alpha", r"Rail absorptivity $\alpha$", (0.80, 0.95)), ("wind_factor", r"Wind factor $f_w$", (0.3, 1.0)),
             ("alpha_c", r"Deck absorptivity $\alpha_c$", (0.5, 0.9))]
    rng = np.random.default_rng(1)
    idx = rng.choice(len(S), 1500, p=W / W.sum())
    prior = (S.alpha.between(0.80, 0.95) & S.wind_factor.between(0.3, 1.0) & S.alpha_c.between(0.5, 0.9)).to_numpy()
    fig, axs = plt.subplots(3, 3, figsize=(W_FULL, 5.6), gridspec_kw={"hspace": 0.12, "wspace": 0.12})
    for i, (ki, li, ri) in enumerate(names):
        for j, (kj, lj, rj) in enumerate(names):
            ax = axs[i, j]
            if i == j:
                bins = np.linspace(*ri, 26)
                ax.hist(S[ki][prior], bins=bins, density=True, color=GREY, alpha=0.6, label="Prior")
                ax.hist(S[ki], bins=bins, weights=W, density=True, color=RAIL, histtype="step", lw=1.6, label="Posterior")
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                med = wq(S[ki].to_numpy(), W, .5)
                ax.axvline(med, color="k", lw=0.8, ymax=0.78)
                ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
                ax.text(0.98, 0.97, f"median {med:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
            elif i > j:
                ax.scatter(S[kj].iloc[idx], S[ki].iloc[idx], s=2, color=RAIL, alpha=0.25, lw=0)
                ax.set_ylim(*ri)
            else:
                ax.set_axis_off()
                continue
            ax.set_xlim(*rj)
            if i == 2:
                ax.set_xlabel(lj)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(li)
            elif i != j:
                ax.set_yticklabels([])
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[0, 1].legend(h, l, loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 0.0))
    axs[0, 1].text(0.0, 0.8, "The reported days constrain the wind factor;\nthe two absorptivities stay close to the prior",
                   transform=axs[0, 1].transAxes, fontsize=9, va="top")
    # Methods:
    # 1. 5000 uniform prior draws (alpha 0.75-0.97, f_w 0.25-1.0, alpha_c 0.4-0.95); shown: base prior box only.
    # 2. Posterior weights: likelihood of the six reported July restriction days (>55 C) and the 65 C reading.
    # 3. Diagonal: prior (grey) and weighted posterior (orange) histograms; off-diagonal: 1500 weighted resamples.
    return fig, "fig_v6_posterior.png"


def fig_risk():
    r = pd.read_csv(RES / "v6_risk_by_summer.csv")
    hh = pd.read_csv(RES / "v6_hour_hist.csv", index_col=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 2.7), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.35})
    cols = {0.0: RAIL, 1.0: "#c0392b", 2.0: "#7b1f1f"}
    labs = {0.0: "Present (NASA POWER)", 1.0: "+1 °C air", 2.0: "+2 °C air"}
    for k, off in enumerate((0.0, 1.0, 2.0)):
        s = r[r.offset == off]
        x = s.year + (k - 1) * 0.22
        a1.errorbar(x, s.days55_med, yerr=[s.days55_med - s.days55_p05, s.days55_p95 - s.days55_med], fmt="o", ms=4,
                    color=cols[off], capsize=2, lw=1, label=labs[off])
    a1.set_xticks(range(2021, 2027), [str(y) if y < 2026 else "2026\n(to Aug)" for y in range(2021, 2027)])
    a1.set_ylabel("Days with rail > 55 °C\n(May–September)")
    a1.set_ylim(0, 125)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=3, columnspacing=0.8, handletextpad=0.3)
    a1.set_title("Days above 55 °C: tens per summer")
    h = hh[[c for c in hh.columns if c.startswith("0.0_")]].sum(axis=1)
    a2.bar(h.index, h / h.sum() * 100, color=RAIL, width=0.8)
    a2.axvline(18, color="k", lw=0.7, ls=":")
    a2.text(18.4, 15, "restriction\nends 18:00", fontsize=8, ha="left", va="top")
    a2.set_xlim(7.5, 22)
    a2.set_xlabel("Hour of day (local)")
    a2.set_ylabel("Share of hours > 55 °C (%)")
    a2.set_title("Hot hours end before 18:00")
    letter(a1, "a"); letter(a2, "b")
    # Methods:
    # 1. v6 model, 1000 posterior draws (all-July calibration), hourly NASA POWER forcing, 1 May-30 Sep (2026: to 31 Aug).
    # 2. A day counts when the hottest of four track directions exceeds 55 C in any hour; points: median over draws, bars: 5-95 %.
    # 3. Warming scenarios add 1 or 2 C to air temperature in the deck and rail models (radiation unchanged).
    # 4. (b) Hours > 55 C by hour of day, present climate, pooled over 2021-2026 and over draws.
    return fig, "fig_v6_risk.png"


def fig_map():
    seg = pd.read_csv(CACHE / "osm_segments.csv")
    azd = pd.read_csv(RES / "v6_risk_by_azimuth.csv")
    a0 = azd[azd.offset == 0].groupby("az").days55_med.mean()
    seg["az_bin"] = (np.round(seg.brg / 45) % 4 * 45).astype(int)
    kx, ky = 111.32 * np.cos(np.radians(41.3)), 110.57

    def xy(df):
        return np.stack([np.stack([(df.lon0 - 69.24) * kx, (df.lat0 - 41.30) * ky], 1),
                         np.stack([(df.lon1 - 69.24) * kx, (df.lat1 - 41.30) * ky], 1)], 1)

    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    und, yd, e = seg[~seg.elev & ~seg.yard], seg[seg.yard], seg[seg.elev]
    ax.add_collection(LineCollection(xy(und), colors=GREY, lw=1.0, zorder=1))
    ax.add_collection(LineCollection(xy(yd), colors="#dcdcdc", lw=0.6, zorder=0))
    cmap, norm = mpl.colormaps["YlOrRd"], mpl.colors.Normalize(vmin=30, vmax=45)
    ax.add_collection(LineCollection(xy(e), colors=cmap(norm(e.az_bin.map(a0).values)), lw=2.4, zorder=2, capstyle="round"))
    ax.set_aspect("equal"); ax.autoscale(); ax.margins(0.04)
    ax.set_xlabel("Distance east (km)"); ax.set_ylabel("Distance north (km)")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Days above 55 °C per summer\n(median, 2021–2026)")
    ax.legend(handles=[Line2D([], [], color=cmap(0.7), lw=2.4, label="Elevated track (bridge=yes)"),
                       Line2D([], [], color=GREY, lw=1.0, label="Underground or at grade"),
                       Line2D([], [], color="#dcdcdc", lw=0.6, label="Depot and yard tracks")],
              loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("NW–SE elevated sections heat most often")
    # Methods:
    # 1. OpenStreetMap railway=subway ways (Overpass export, 2026) split into straight segments; elevated = bridge=yes mainline.
    # 2. Each segment's axis bearing (0-180 deg) rounded to the nearest modelled direction (0, 45, 90, 135 deg).
    # 3. Colour: median days per summer with rail > 55 C for that direction (v6 model, 1000 posterior draws), mean of 2021-2026.
    # 4. Distances from 41.30 N, 69.24 E, equirectangular projection.
    return fig, "fig_v6_map.png"


def fig_ml():
    s = pd.read_csv(RES / "ml_v6" / "ml_v6_scores.csv")
    order = [("air only", "Baseline T_air + 17 C", "Air + 17 °C"), ("air only", "Baseline 1.5 x T_air", "1.5 × air"),
             ("Weather only", "XGBoost", "XGBoost, weather"),
             ("Hong et al. features", "PR2", "PR2, +sun"), ("Hong et al. features", "Neural network", "MLP, +sun"),
             ("Hong et al. features", "Random forest", "RF, +sun"), ("Hong et al. features", "SVR", "SVR, +sun"),
             ("Hong et al. features", "XGBoost", "XGBoost, +sun"),
             ("+ satellite irradiance", "PR2", "PR2, +sat"), ("+ satellite irradiance", "Neural network", "MLP, +sat"),
             ("+ satellite irradiance", "Random forest", "RF, +sat"), ("+ satellite irradiance", "SVR", "SVR, +sat"),
             ("+ satellite irradiance", "XGBoost", "XGBoost, +sat")]
    fig, ax = plt.subplots(figsize=(W_FULL, 3.6))
    cols = {2021: GREY, 2025: DECK, 2026: RAIL}
    y = np.arange(len(order))[::-1]
    for k, yr in enumerate((2021, 2025, 2026)):
        for yi, (f, m, _) in zip(y, order):
            r = s[(s.features == f) & (s.model == m) & (s.test_year == yr)].iloc[0]
            ax.errorbar(r.RMSE_mean, yi + (1 - k) * 0.22, xerr=[[r.RMSE_mean - r.RMSE_lo], [r.RMSE_hi - r.RMSE_mean]],
                        fmt="o", ms=3.5, color=cols[yr], capsize=1.5, lw=0.9, label=str(yr) if yi == y[0] else None)
    ax.set_yticks(y, [o[2] for o in order])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Test RMSE against the physical model (°C, log scale)")
    ax.legend(title="Test summer", loc="lower right", fontsize=7, title_fontsize=7)
    ax.set_title("Sun geometry and satellite radiation, not the algorithm, set the error")
    # Methods:
    # 1. Target: v6 model with 2022-only calibrated parameters, hottest direction, hourly, May-Sep; training 2022-2024.
    # 2. Hyper-parameters by leave-one-year-out CV inside 2022-2024; scaling inside the pipeline.
    # 3. Points: mean test RMSE over 5 seeds (XGBoost, RF, MLP) or one fit (SVR, PR2, baselines);
    #    bars: 95 % moving-block bootstrap interval over days (5-day blocks, 1000 resamples).
    return fig, "fig_v6_ml.png"


def fig_warning():
    w = pd.read_csv(RES / "v6_early_warning_real_forecasts.csv")
    w = w[w.method.isin(["physics + output MOS", "xgb + output MOS"]) & (w.threshold == 53)]
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, yr in zip(axs, (2025, 2026)):
        for meth, col, lab in (("physics + output MOS", RAIL, "Physics"), ("xgb + output MOS", DECK, "XGBoost")):
            s = w[(w.method == meth) & (w.year == yr)].sort_values("lead_day")
            ax.plot(s.lead_day, s.POD, "-o", color=col, ms=4, lw=1.4, label=f"{lab}: hit rate")
            ax.plot(s.lead_day, s.FAR, "--s", color=col, ms=4, lw=1.2, label=f"{lab}: false-alarm ratio")
        ax.set_xticks([0, 1, 2], ["0 d", "1 d", "2 d"])
        ax.set_xlim(-0.25, 2.25)
        ax.set_xlabel("Forecast lead (days)")
        ax.set_title(f"{yr}" + (" (May–August)" if yr == 2026 else " (May–September)"))
        ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("Fraction")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)
    letter(axs[0], "a"); letter(axs[1], "b")
    # Methods:
    # 1. Open-Meteo previous-runs forecasts (temperature, cloud, 10-m wind, short-wave) at 41.30 N 69.21 E, leads 0-2 days.
    # 2. Physics: v6 model (median all-July parameters) forced by the forecast (Erbs split, cloud-based sky); XGBoost trained
    #    on NASA POWER 2022-2024 with forecastable features. Both corrected by a linear output MOS fitted on summer 2024 only.
    # 3. Truth: v6 model driven by NASA POWER; a warning day is a forecast daily maximum above 53 C.
    return fig, "fig_v6_warning.png"


FIGS = {"diurnal": fig_diurnal, "events": fig_events, "posterior": fig_posterior, "risk": fig_risk, "map": fig_map,
        "ml": fig_ml, "warning": fig_warning}

if __name__ == "__main__":
    style()
    for name in (sys.argv[2:] or FIGS):
        fig, fn = FIGS[name]()
        (RES / "figures").mkdir(exist_ok=True)
        fig.savefig(RES / "figures" / fn)
        plt.close(fig)
        print("wrote", fn)
