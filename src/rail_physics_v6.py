"""
Rail physics v6: vectorised over parameter samples, with a physically based
deck model instead of the empirical deck-excess coefficient beta.

Changes with respect to rail_physics.py (v4)
--------------------------------------------
1. Deck temperature: a 1-D concrete slab (thickness d, n layers) heated by the
   sun at the top surface and exchanging heat with the air (convection), the
   sky (longwave) and, at the shaded underside, with air at T_a:
       rho_c c_c dT/dt = k d2T/dz2
       top:    -k dT/dz = alpha_c G_h + eps_c L_down - eps_c sigma T^4 - h(f_w v)(T - T_a)
       bottom:  k dT/dz = h_b (T - T_a)
   Implicit (backward Euler) in time, longwave linearised about the previous
   step; Thomas algorithm, vectorised over samples.
   The single free deck parameter is the solar absorptivity alpha_c of the
   deck surface (concrete/ballast, physically 0.5-0.9).
2. Sky-view share F_up is computed from the R65 profile geometry (each
   perimeter element sees the sky with weight (1 + n_z)/2 for an outward
   unit normal n), not calibrated.
3. Everything is vectorised over N parameter samples: the time loop runs once
   and each step updates all samples (Newton for the rail, Thomas for the deck).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import rail_physics as rp

SIGMA = rp.SIGMA
ROOT = rp.ROOT


# ---------------------------------------------------------------- geometry
def r65_geometry(exclude_foot_base: bool = True) -> dict:
    """Perimeter (m) and geometric sky-view share F_up of the R65 profile."""
    p = pd.read_csv(ROOT / "data" / "rail_profiles" / "R65.csv")
    s = p[p["Y"] == p["Y"].iloc[0]]
    x, z = s["X"].to_numpy(float), s["Z"].to_numpy(float)
    x2, z2 = np.roll(x, -1), np.roll(z, -1)
    dx, dz = x2 - x, z2 - z
    L = np.hypot(dx, dz)
    keep = L > 0
    # orientation: positive area -> counter-clockwise -> outward normal = (dz, -dx)/L
    area = 0.5 * np.sum(x * z2 - x2 * z)
    sgn = 1.0 if area > 0 else -1.0
    nz = sgn * (-dx) / np.where(L > 0, L, 1)
    base = (np.abs(z) < 1e-6) & (np.abs(z2) < 1e-6)  # underside of the foot (z = 0)
    use = keep & ~(base if exclude_foot_base else np.zeros_like(base))
    per = float(L[use].sum())
    f_up = float(np.sum(L[use] * (1 + nz[use]) / 2) / per)
    return {"perimeter_m": per, "f_up": f_up, "foot_base_m": float(L[base].sum()), "area_m2": rp.R65_AREA_M2}


# ---------------------------------------------------------------- sky
def sky_t4(df: pd.DataFrame, ta_k: np.ndarray, measured: bool) -> np.ndarray:
    if measured and "lw_down_wm2" in df:
        t4 = df["lw_down_wm2"].to_numpy(float) / SIGMA
        ta0 = df["air_temp_c"].to_numpy(float) + 273.15
        return t4 * (ta_k / ta0) ** 4  # only differs from t4 when air is shifted (warming runs)
    c = np.clip(df["cloud_frac"].to_numpy(float), 0, 1) if "cloud_frac" in df else np.clip(df["cloud_pct"].to_numpy(float) / 100, 0, 1)
    return (1 - c) * (0.0552 * ta_k**1.5) ** 4 + c * ta_k**4


# ---------------------------------------------------------------- deck slab
def deck_surface(df: pd.DataFrame, alpha_c, wind_factor, *, air_offset_c: float = 0.0, measured_sky: bool = True,
                 thickness: float = 0.25, n: int = 10, k: float = 1.8, rho: float = 2400.0, c: float = 900.0,
                 eps_c: float = 0.9, h_bottom: float = 4.0, max_gap_h: float = 2.0) -> np.ndarray:
    """Top-surface temperature (K) of the deck slab, shape (T, N)."""
    alpha_c = np.atleast_1d(np.asarray(alpha_c, float))
    fw = np.broadcast_to(np.atleast_1d(np.asarray(wind_factor, float)), alpha_c.shape)
    N, T = alpha_c.size, len(df)
    ta = df["air_temp_c"].to_numpy(float) + air_offset_c + 273.15
    g = df["ghi_cloudy"].to_numpy(float)
    lw = SIGMA * sky_t4(df, ta, measured_sky)  # downward longwave W/m2
    v = df["wind_speed_ms"].to_numpy(float)
    idx = df.index.values
    newseg = np.r_[True, np.diff(idx).astype("timedelta64[s]").astype(float) > max_gap_h * 3600]
    dts = np.r_[3600.0, np.diff(idx).astype("timedelta64[s]").astype(float)]
    dz = thickness / (n - 1)  # n nodes span the slab; end nodes carry half cells
    C = rho * c * dz  # heat capacity per node (J/m2K); surface nodes half
    cap = np.full(n, C); cap[0] = cap[-1] = C / 2
    kd = k / dz
    out = np.empty((T, N))
    Tn = np.empty((n, N))
    for i in range(T):
        if newseg[i]:
            Tn[:] = ta[i]
            out[i] = ta[i]
            continue
        dt = dts[i]
        h = rp.hconv(v[i] * fw)  # (N,)
        Ts = Tn[0]
        # linearised emission: eps sigma T^4 ~ eps sigma (4 Ts^3 T - 3 Ts^4)
        hr = 4 * eps_c * SIGMA * Ts**3
        src_top = alpha_c * g[i] + eps_c * lw[i] + 3 * eps_c * SIGMA * Ts**4 + h * ta[i]
        # tridiagonal system A T_new = rhs, a (sub), b (diag), cc (super)
        a = np.zeros((n, N)); b = np.zeros((n, N)); cc = np.zeros((n, N)); rhs = np.zeros((n, N))
        for j in range(n):
            b[j] = cap[j] / dt
            rhs[j] = cap[j] / dt * Tn[j]
            if j > 0:
                a[j] = -kd; b[j] += kd
            if j < n - 1:
                cc[j] = -kd; b[j] += kd
        b[0] += hr + h
        rhs[0] += src_top
        b[-1] += h_bottom
        rhs[-1] += h_bottom * ta[i]
        # Thomas
        for j in range(1, n):
            m = a[j] / b[j - 1]
            b[j] = b[j] - m * cc[j - 1]
            rhs[j] = rhs[j] - m * rhs[j - 1]
        Tn[-1] = rhs[-1] / b[-1]
        for j in range(n - 2, -1, -1):
            Tn[j] = (rhs[j] - cc[j] * Tn[j + 1]) / b[j]
        out[i] = Tn[0]
    return out


# ---------------------------------------------------------------- rail
def rail(df: pd.DataFrame, alpha, wind_factor, t_deck_k: np.ndarray, *, f_up: float, perimeter_m: float, deck_albedo=0.0,
         air_offset_c: float = 0.0, measured_sky: bool = True, rail_emissivity: float = 0.7,
         area_m2: float = rp.R65_AREA_M2, max_gap_h: float = 2.0) -> np.ndarray:
    """Rail temperature (deg C), shape (T, N), extended heat balance with a given deck temperature.

    deck_albedo = 1 - alpha_c: share of global irradiance that the deck reflects; the downward-facing
    part of the rail, (1 - F_up) P, receives it as diffuse shortwave."""
    alpha = np.atleast_1d(np.asarray(alpha, float))
    N, T = alpha.size, len(df)
    fw = np.broadcast_to(np.atleast_1d(np.asarray(wind_factor, float)), alpha.shape)
    ta = df["air_temp_c"].to_numpy(float) + air_offset_c + 273.15
    tsky4 = sky_t4(df, ta, measured_sky)
    As = df["As"].to_numpy(float)
    q_in = alpha[None, :] * (As * df["dni_cloudy"].to_numpy(float) + f_up * perimeter_m * df["dhi_cloudy"].to_numpy(float))[:, None]
    # shortwave reflected by the deck onto the downward-facing part of the rail (diffuse reflector)
    alb = np.broadcast_to(np.atleast_1d(np.asarray(deck_albedo, float)), alpha.shape)
    q_in = q_in + (alpha * alb)[None, :] * ((1 - f_up) * perimeter_m * df["ghi_cloudy"].to_numpy(float))[:, None]
    v = df["wind_speed_ms"].to_numpy(float)
    idx = df.index.values
    newseg = np.r_[True, np.diff(idx).astype("timedelta64[s]").astype(float) > max_gap_h * 3600]
    dts = np.r_[3600.0, np.diff(idx).astype("timedelta64[s]").astype(float)]
    P, er, m = perimeter_m, rail_emissivity, 7850.0 * area_m2
    out = np.empty((T, N))
    x = np.full(N, ta[0])
    for i in range(T):
        if newseg[i]:
            x = np.full(N, ta[i]); out[i] = x - 273.15; continue
        Tp = x.copy(); dt = dts[i]
        h = rp.hconv(v[i] * fw)
        td4 = t_deck_k[i] ** 4
        for _ in range(20):
            rad = er * SIGMA * P * (f_up * (x**4 - tsky4[i]) + (1 - f_up) * (x**4 - td4))
            drad = er * SIGMA * P * 4 * x**3
            K = m * rp.cp_steel(x - 273.15)
            net = q_in[i] - h * P * (x - ta[i]) - rad
            gg = x - Tp - dt / K * net
            dg = 1 + dt / K * (h * P + drad)
            step = gg / dg
            x = x - step
            if np.max(np.abs(step)) < 1e-5:
                break
        out[i] = x - 273.15
    return out


def published(df: pd.DataFrame, max_gap_h: float = 2.0) -> np.ndarray:
    """M0: the published CNU configuration on the same inputs (deg C, 1-D)."""
    return rp.simulate_segments(df, rp.Params(), max_gap_h=max_gap_h).to_numpy()


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w)[o]) / np.sum(w)
    return float(np.interp(q, cw, np.asarray(x)[o]))
