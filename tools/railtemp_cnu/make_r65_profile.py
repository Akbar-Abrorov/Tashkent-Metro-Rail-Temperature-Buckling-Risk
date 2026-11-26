"""
Build an approximate GOST R65 rail cross-section in the railtemp package's
CSV format (Point,X,Y,Z; metres; the same outline repeated at Y=0 and Y=1
for a 1 m rail segment).

WHY: railtemp only ships European UIC profiles. Tashkent's elevated metro is
1520 mm Russian-standard track commissioned by Uzbekistan Railways, whose
standard rail is R65 (GOST R 51685-2013). No public drawing with exact
outline coordinates was available, so the outline is derived from UIC60 by
scaling each zone to R65's published key dimensions:

               UIC60     R65 (GOST R 51685-2013)
  height       172 mm    180 mm
  head width    72 mm     75 mm
  foot width   150 mm    150 mm
  web          16.5 mm    18 mm
  area         76.70 cm2  82.65 cm2   <- the web scale is tuned to hit this

The result matches R65's height, widths and steel area (which sets the
rail's heat capacity). Fine details of the outline (fillets) are UIC60's.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from railtemp.utils import load_section_coordinates

OUT = Path(__file__).resolve().parents[2] / "data" / "rail_profiles" / "R65.csv"
TARGET_AREA_M2 = 82.65e-4
H_UIC, H_R65 = 0.172, 0.180
FOOT_TOP_Z = 0.030   # UIC60: foot/web transition
HEAD_BOT_Z = 0.124   # UIC60: web/head transition


def area(x, z):
    return 0.5 * abs(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))


def transform(x, z, k_web):
    kx = np.where(z <= FOOT_TOP_Z, 1.0, np.where(z >= HEAD_BOT_Z, 75 / 72, k_web))
    return x * kx, z * H_R65 / H_UIC


def main():
    uic = load_section_coordinates("UIC60")
    side = uic[uic["Y"] == uic["Y"].iloc[0]]
    x, z = side["X"].to_numpy(float), side["Z"].to_numpy(float)
    # solve web scale so that area matches R65
    lo, hi = 0.8, 2.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if area(*transform(x, z, mid)) < TARGET_AREA_M2:
            lo = mid
        else:
            hi = mid
    xr, zr = transform(x, z, mid)
    rows = []
    for yv in uic["Y"].unique():
        for i, (a, b) in enumerate(zip(xr, zr)):
            rows.append((f"{'A' if yv == uic['Y'].unique()[0] else 'B'}{i+1}", round(a, 5), yv, round(b, 5)))
    out = pd.DataFrame(rows, columns=["Point", "X", "Y", "Z"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"web scale={mid:.3f}  area={area(xr, zr)*1e4:.2f} cm2  height={zr.max()*1000:.0f} mm  "
          f"head width={np.ptp(xr[zr > 0.15])*1000:.1f} mm  foot={np.ptp(xr)*1000:.0f} mm -> {OUT}")
    print(f"UIC60 area for reference: {area(x, z)*1e4:.2f} cm2")


if __name__ == "__main__":
    main()
