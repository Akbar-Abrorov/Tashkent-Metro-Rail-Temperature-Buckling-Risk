"""
Model v4: the extended physics calibrated directly on the REPORTED
restriction days, driven by NASA POWER satellite inputs (measured direct
and diffuse sun, measured sky longwave) - instead of v3's indirect target
("hot days with air >= 41 C average ~60 C").

Evidence used (data/events/tashkent_metro_heat_events.csv):
  * July restriction days 2022-07-20, 2022-07-22, 2026-07-15/16/17/19:
    the rail passed 55 C  -> weight  P(max > 55)  = logistic((Tmax - 55) / 1.5)
  * 2022-07-22 the metro measured 65 C -> Gaussian(Tmax; 65, sd 4)
    (sd 4 C: a single reading, possibly a hot spot / steel parts)
  * the two June restrictions (2021-06-02, 2022-06-27, air 36-40 C) are NOT
    used: they may have been preventive (rule "until 18:00"); they are
    reported as a test instead.
Tmax = the day's maximum over the four track directions (the restriction
applies to the whole line, so the hottest segment decides).

Prior (plausible physics): absorptivity U(0.80, 0.95); rail-level wind
U(0.5, 1.0) x 10 m wind; deck excess beta U(0, 0.05) K per W/m2; sky view
U(0.4, 0.6). Weighted posterior -> median settings = model v4.

Out-of-sample check: calibrate on 2022 events only and predict 2026, and
the reverse.

    python src/calibrate_v4.py   (~3 min)
-> outputs/v4_mc_samples.csv, outputs/v4_params.json, outputs/v4_crosscheck.csv
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rail_physics as rp  # noqa: E402

OUT = rp.ROOT / "outputs"
AZ = [0, 45, 90, 135]
OVER55 = ["2022-07-20", "2022-07-22", "2026-07-15", "2026-07-16", "2026-07-17", "2026-07-19"]
MEASURED = {"2022-07-22": 65.0}
JUNE_TEST = ["2021-06-02", "2022-06-27"]
N = 600


def windows(df: pd.DataFrame, days: list[str], spin_up_days: int = 3) -> list[pd.DataFrame]:
    out = []
    for d in days:
        t = pd.Timestamp(d)
        out.append(df.loc[t - pd.Timedelta(days=spin_up_days): t + pd.Timedelta(hours=23, minutes=59)])
    return out


def day_max(inputs: dict, p: rp.Params, days: list[str]) -> pd.Series:
    vals = {}
    for az, df in inputs.items():
        for d, w in zip(days, windows(df, days)):
            m = rp.simulate(w, p).loc[d].max()
            vals[d] = max(vals.get(d, -99), m)
    return pd.Series(vals)


def loglik(tmax: pd.Series, days_over55: list[str], measured: dict) -> float:
    ll = 0.0
    for d in days_over55:
        ll += np.log(1 / (1 + np.exp(-(tmax[d] - 55.0) / 1.5)) + 1e-12)
    for d, v in measured.items():
        if d in tmax:
            ll += -0.5 * ((tmax[d] - v) / 4.0) ** 2
    return ll


def wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w)[o]) / np.sum(w)
    return float(np.interp(q, cw, np.asarray(x)[o]))


def main() -> None:
    rng = np.random.default_rng(2026)
    inputs = {az: rp.load_inputs_power(az) for az in AZ}
    all_days = OVER55 + JUNE_TEST
    rows = []
    for i in range(N):
        p = rp.Params(absorptivity=rng.uniform(0.80, 0.95), wind_factor=rng.uniform(0.5, 1.0),
                      deck_beta=rng.uniform(0.0, 0.05), f_up=rng.uniform(0.4, 0.6),
                      exclude_foot_base=True, extended=True, measured_sky=True)
        tmax = day_max(inputs, p, all_days)
        r = {"absorptivity": p.absorptivity, "wind_factor": p.wind_factor, "deck_beta": p.deck_beta, "f_up": p.f_up,
             **{f"tmax_{d}": tmax[d] for d in all_days}}
        r["ll_all"] = loglik(tmax, OVER55, MEASURED)
        r["ll_2022"] = loglik(tmax, [d for d in OVER55 if d.startswith("2022")], MEASURED)
        r["ll_2026"] = loglik(tmax, [d for d in OVER55 if d.startswith("2026")], {})
        rows.append(r)
        if i % 100 == 0:
            print(i, flush=True)
    mc = pd.DataFrame(rows)
    for k in ["all", "2022", "2026"]:
        mc[f"w_{k}"] = np.exp(mc[f"ll_{k}"] - mc[f"ll_{k}"].max())
    mc.to_csv(OUT / "v4_mc_samples.csv", index=False)

    w = mc["w_all"].to_numpy()
    params = {k: wq(mc[k], w, 0.5) for k in ["absorptivity", "wind_factor", "deck_beta", "f_up"]}
    ranges = {k: [wq(mc[k], w, 0.05), wq(mc[k], w, 0.95)] for k in params}
    v4 = rp.Params(**params, exclude_foot_base=True, extended=True, measured_sky=True)
    tmax_v4 = day_max(inputs, v4, all_days)
    ess = w.sum() ** 2 / (w ** 2).sum()
    (OUT / "v4_params.json").write_text(json.dumps({
        "params": asdict(v4), "posterior_90pct_ranges": ranges, "effective_samples": ess,
        "event_day_max_c": {d: round(v, 1) for d, v in tmax_v4.items()},
        "note": "v4 = extended physics with NASA POWER inputs, calibrated on reported restriction days (src/calibrate_v4.py)"},
        indent=2))
    print(json.dumps({"params": params, "ranges": ranges, "ess": ess}, indent=2))
    print(tmax_v4.round(1))

    # out-of-sample: calibrate on one year, predict the other
    cc = []
    for fit, test in [("2022", "2026"), ("2026", "2022")]:
        wf = mc[f"w_{fit}"].to_numpy()
        for d in [x for x in OVER55 if x.startswith(test)] + (JUNE_TEST if test == "2022" else []):
            col = f"tmax_{d}"
            cc.append({"calibrated_on": fit, "test_day": d, "reported": "65 C" if d in MEASURED else (">55 C" if d in OVER55 else "restriction (June)"),
                       "predicted_median_c": round(wq(mc[col], wf, 0.5), 1),
                       "predicted_90pct": f"{wq(mc[col], wf, 0.05):.1f}-{wq(mc[col], wf, 0.95):.1f}",
                       "P(over 55)": round(float(np.sum(wf * (mc[col] > 55)) / wf.sum()), 2)})
    for d in JUNE_TEST:
        col = f"tmax_{d}"
        cc.append({"calibrated_on": "all (July events)", "test_day": d, "reported": "restriction (June)",
                   "predicted_median_c": round(wq(mc[col], w, 0.5), 1),
                   "predicted_90pct": f"{wq(mc[col], w, 0.05):.1f}-{wq(mc[col], w, 0.95):.1f}",
                   "P(over 55)": round(float(np.sum(w * (mc[col] > 55)) / w.sum()), 2)})
    cc = pd.DataFrame(cc)
    cc.to_csv(OUT / "v4_crosscheck.csv", index=False)
    print(cc.to_string(index=False))


if __name__ == "__main__":
    main()
