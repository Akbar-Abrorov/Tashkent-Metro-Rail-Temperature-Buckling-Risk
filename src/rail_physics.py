"""
Fast re-implementation of the RailTemp/CNU heat balance, plus the heat
sources it leaves out that matter on Tashkent's elevated concrete viaducts.

ORIGINAL CNU BALANCE (Hong et al. 2019; railtemp package), per 1 m of rail:
    rho*c(T)*V * dT/dt = a*As*SR  -  h(wind)*Ac*(T-Ta)  -  e_r*e_amb*sigma*Ar*(T^4 - Ta^4)
  - only the DIRECT sun beam heats the rail (As = sun-facing area)
  - the rail radiates to surroundings that are all at AIR temperature

"TASHKENT" EXTENSION (extended=True) replaces the last term and adds one:
  + diffuse sky light on the upper half of the rail:        a * F_up * Ar * DHI
  - radiation exchange, split by what the rail "sees":
        upper half -> sky (colder than air; Swinbank 1963, mixed with
                      air temperature by cloud cover)
        lower half -> concrete deck/ballast, which is HOTTER than air in
                      sun: T_deck = Ta + beta * GHI  (beta in K per W/m2)
    e_r*sigma*Ar*[ F_up*(T^4 - Tsky^4) + F_down*(T^4 - Tdeck^4) ]
With extended=False and the same inputs it reproduces railtemp's own
output (checked in notebook 04), so differences come only from the added
physics.

Implicit (backward) Euler with hourly steps and a Newton solve per step,
like railtemp, but on numpy arrays: ~0.3 s for 2.5 years of hourly data,
which makes Monte Carlo and climate scenarios practical.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIGMA = 5.670374419e-8
WEATHER = ROOT / "data" / "raw" / "tashkent_weather_2023-06-01_2026-01-01.csv"

# R65 geometry (from data/rail_profiles/R65.csv; see make_r65_profile.py)
R65_AREA_M2 = 82.65e-4
R65_PERIMETER_M = None  # filled lazily from the profile file
FOOT_WIDTH_M = 0.150


def r65_perimeter() -> float:
    global R65_PERIMETER_M
    if R65_PERIMETER_M is None:
        p = pd.read_csv(ROOT / "data" / "rail_profiles" / "R65.csv")
        s = p[p["Y"] == p["Y"].iloc[0]]
        x, z = s["X"].to_numpy(float), s["Z"].to_numpy(float)
        R65_PERIMETER_M = float(np.sum(np.hypot(np.roll(x, -1) - x, np.roll(z, -1) - z)))
    return R65_PERIMETER_M


@dataclass(frozen=True)
class Params:
    absorptivity: float = 0.8        # rail steel solar absorptivity
    rail_emissivity: float = 0.7
    ambient_emissivity: float = 0.5  # original CNU only
    wind_factor: float = 1.0         # rail-level wind / 10 m station wind
    exclude_foot_base: bool = False  # underside on pads -> not cooled
    solar_input: str = "dni"         # "dni" (beam) or "ghi"
    solar_gain: float = 1.0          # lumped correction (v2 calibration)
    extended: bool = False           # add diffuse + sky/deck radiation
    f_up: float = 0.5                # share of rail surface seeing the sky
    deck_beta: float = 0.02          # K per W/m2: deck surface excess over air
    air_offset_c: float = 0.0        # climate scenario: + degrees on air temp
    measured_sky: bool = False       # use measured downward longwave (NASA POWER) for the sky


def hconv(wind: np.ndarray) -> np.ndarray:
    """railtemp's convection coefficient (W/m2K)."""
    return np.where(wind <= 5, 5.6 + 4.0 * wind, 7.2 * np.power(np.maximum(wind, 1e-9), 0.78))


def cp_steel(t_c: np.ndarray | float):
    """EN 1993-1-2 specific heat of steel (J/kgK), as in railtemp."""
    t = np.maximum(t_c, 20.0)
    return 425 + 0.773 * t - 1.69e-3 * t**2 + 2.22e-6 * t**3


def kasten(okta: np.ndarray) -> np.ndarray:
    n = np.clip(okta, 0, 8)
    return 1.0 - 0.75 * (n / 8.0) ** 3.4


def load_inputs(azimuth: int = 90, weather_csv: Path = WEATHER) -> pd.DataFrame:
    """Weather + cached sun-exposed area As for one track direction."""
    w = pd.read_csv(weather_csv, index_col=0)
    w.index = pd.to_datetime(w.index, utc=True).tz_convert("Asia/Tashkent").tz_localize(None)
    sa = pd.read_csv(ROOT / "data" / "processed" / f"sun_area_R65_az{azimuth}.csv", index_col=0, parse_dates=True)
    df = w.join(sa[["As", "Tr_cnu_reference"]], how="inner")
    kc = kasten(df["cloud_cover_okta"].to_numpy(float))
    df["dni_cloudy"] = df["clearsky_dni_wm2"] * kc
    df["ghi_cloudy"] = df["clearsky_ghi_wm2"] * kc
    df["dhi_cloudy"] = df["clearsky_dhi_wm2"] * kc
    return df


def simulate(df: pd.DataFrame, p: Params = Params(), t0: float | None = None) -> pd.Series:
    ta = df["air_temp_c"].to_numpy(float) + p.air_offset_c + 273.15
    sr = (df["dni_cloudy"] if p.solar_input == "dni" else df["ghi_cloudy"]).to_numpy(float) * p.solar_gain
    As = df["As"].to_numpy(float)
    h = hconv(df["wind_speed_ms"].to_numpy(float) * p.wind_factor)
    per = r65_perimeter() - (FOOT_WIDTH_M if p.exclude_foot_base else 0.0)
    Ac = Ar = per
    V = R65_AREA_M2  # 1 m length
    dt = np.diff(df.index.values).astype("timedelta64[s]").astype(float)
    q_in = p.absorptivity * As * sr
    if p.extended:
        q_in = q_in + p.absorptivity * p.f_up * Ar * df["dhi_cloudy"].to_numpy(float)
        if p.measured_sky and "lw_down_wm2" in df:
            # effective sky temperature from measured downward longwave radiation
            tsky4 = df["lw_down_wm2"].to_numpy(float) / SIGMA
            if p.air_offset_c:  # warmer air -> sky emits more, in proportion to T^4
                ta0 = df["air_temp_c"].to_numpy(float) + 273.15
                tsky4 = tsky4 * (ta / ta0) ** 4
        else:
            c = np.clip(df["cloud_cover_okta"].to_numpy(float) / 8.0, 0, 1)
            tsky4 = (1 - c) * (0.0552 * ta**1.5) ** 4 + c * ta**4
        tdeck4 = (ta + p.deck_beta * df["ghi_cloudy"].to_numpy(float)) ** 4
    T = np.empty(len(ta))
    T[0] = (t0 if t0 is not None else ta[0] - 273.15) + 273.15
    er = p.rail_emissivity * p.ambient_emissivity
    for i in range(1, len(ta)):
        Tp, k = T[i - 1], 7850.0 * V
        x = Tp
        for _ in range(30):  # Newton on g(x) = x - Tp - dt/K(x) * (Q_in - Q_out(x))
            if p.extended:
                rad = p.rail_emissivity * SIGMA * Ar * (p.f_up * (x**4 - tsky4[i]) + (1 - p.f_up) * (x**4 - tdeck4[i]))
                drad = p.rail_emissivity * SIGMA * Ar * 4 * x**3
            else:
                rad = er * SIGMA * Ar * (x**4 - ta[i] ** 4)
                drad = er * SIGMA * Ar * 4 * x**3
            K = k * cp_steel(x - 273.15)
            net = q_in[i] - h[i] * Ac * (x - ta[i]) - rad
            g = x - Tp - dt[i - 1] / K * net
            dg = 1 + dt[i - 1] / K * (h[i] * Ac + drad)
            step = g / dg
            x -= step
            if abs(step) < 1e-6:
                break
        T[i] = x
    return pd.Series(T - 273.15, index=df.index, name="rail_temp_c")


def summer_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.isin(idx.month, [6, 7, 8])


def hot_day_stats(rail: pd.Series, air: pd.Series, hot_air_c: float = 41.0) -> dict:
    d = pd.DataFrame({"rail": rail.resample("D").max(), "air": air.resample("D").max()}).dropna()
    d = d[summer_mask(d.index)]
    hot = d[d["air"] >= hot_air_c]
    n_years = len(set(d.index.year))
    return {
        "hot_day_rail_max_mean": hot["rail"].mean(),
        "max_rail": d["rail"].max(),
        "days_over_55_per_summer": (d["rail"] > 55).sum() / n_years,
        "days_over_60_per_summer": (d["rail"] > 60).sum() / n_years,
        "days_over_65_per_summer": (d["rail"] > 65).sum() / n_years,
    }


def with_params(p: Params, **kw) -> Params:
    return replace(p, **kw)


def load_inputs_power(azimuth: int = 90) -> pd.DataFrame:
    """NASA POWER inputs (measured satellite sunlight: DNI, diffuse, GHI,
    downward longwave) + cached As, for May-Sep 2021-2026."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import nasa_power

    d = nasa_power.summers(nasa_power.load())
    d.index = d.index.tz_localize(None)
    sa = pd.read_csv(ROOT / "data" / "processed" / f"sun_area_power_R65_az{azimuth}.csv", index_col=0, parse_dates=True)
    df = d.join(sa[["As"]], how="inner")
    df["dni_cloudy"] = df["dni_wm2"]
    df["ghi_cloudy"] = df["ghi_wm2"]
    df["dhi_cloudy"] = df["dhi_wm2"]
    return df


def simulate_segments(df: pd.DataFrame, p: Params = Params(), max_gap_h: float = 2.0) -> pd.Series:
    """Run simulate() separately on each continuous stretch (e.g. each summer)."""
    gap = df.index.to_series().diff() > pd.Timedelta(hours=max_gap_h)
    parts = [simulate(g, p) for _, g in df.groupby(gap.cumsum())]
    return pd.concat(parts)
