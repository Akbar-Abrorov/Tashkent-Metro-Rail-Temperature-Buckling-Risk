"""
What do heat speed restrictions cost passengers? A simple, transparent
upper-bound estimate for the elevated 30 Years of Independence (ring) line.

Inputs (sources in docs/for_the_paper.md):
  * line length 21.9 km, 14 stations (Wikipedia, Tashkent Metro)
  * restriction: max speed 60 -> 40 km/h on elevated lines; the metro applies
    it "every day until 18:00" once declared (July 2026 announcement)
  * waits up to 14 min during restrictions (metro announcement)

Running time at a speed cap v over distance L is at least L/v, so slowing
from 60 to 40 km/h adds at most L/40 - L/60 = L/120 hours = 0.5 min per km.
End to end (21.9 km): up to ~11 extra minutes. Station dwell, acceleration
and parts of the line already slower than 40 km/h make the real number
smaller, so these are UPPER bounds.

Two ways of counting restricted time:
  A. "physics": only hours when the tuned model says rail > 55 C
  B. "metro practice": every day with rail > 55 C at any hour, restricted
     from opening (05:00) to 18:00 = 13 h

    python src/passenger_impact.py -> outputs/passenger_impact.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LINE_KM = 21.9
EXTRA_MIN_PER_KM = 60 * (1 / 40 - 1 / 60)  # 0.5


def main() -> None:
    rows = []
    for az in [0, 45, 90, 135]:
        s = pd.read_csv(ROOT / f"data/processed/rail_v3_R65_az{az}.csv", index_col=0, parse_dates=True)["rail_temp_c"]
        for year in sorted(set(s.index.year)):
            summer = s[(s.index >= f"{year}-05-01") & (s.index < f"{year}-10-01")]
            if len(summer) < 24 * 100:
                continue
            hours = int((summer > 55).sum())
            days = int((summer.resample("D").max() > 55).sum())
            rows.append({"azimuth_deg": az, "year": year, "physics_restricted_hours": hours, "restriction_days": days,
                         "metro_practice_restricted_hours": days * 13,
                         "extra_min_per_end_to_end_trip_max": round(LINE_KM * EXTRA_MIN_PER_KM, 1)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs/passenger_impact.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
