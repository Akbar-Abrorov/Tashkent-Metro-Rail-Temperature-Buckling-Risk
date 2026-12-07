"""
Load NASA POWER hourly data (CERES satellite sunlight + MERRA-2 weather) for
Tashkent and turn it into model inputs.

File: data/raw/nasa_power_hourly_2021-01-01_2026-11-30.csv, downloaded from
https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,
ALLSKY_SFC_SW_DIFF,CLRSKY_SFC_SW_DWN,ALLSKY_SFC_LW_DWN,CLOUD_AMT,T2M,WS10M,WS2M,RH2M,PRECTOTCORR,PS
&community=RE&longitude=69.2401&latitude=41.2995&start=20210101&end=20261130&time-standard=UTC&format=CSV

Timing: POWER hourly values are averages over the hour that STARTS at the
stamped UTC hour (checked: the sunlight peak sits half an hour after the
stamp around solar noon), so each value is placed at the middle of its hour.
Sunlight (CERES) ends on 2026-08-31; weather (MERRA-2) runs to 2026-11-30.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "raw" / "nasa_power_hourly_2021-01-01_2026-11-30.csv"

RENAME = {
    "ALLSKY_SFC_SW_DWN": "ghi_wm2", "ALLSKY_SFC_SW_DNI": "dni_wm2", "ALLSKY_SFC_SW_DIFF": "dhi_wm2",
    "CLRSKY_SFC_SW_DWN": "clearsky_ghi_wm2", "ALLSKY_SFC_LW_DWN": "lw_down_wm2", "CLOUD_AMT": "cloud_pct",
    "T2M": "air_temp_c", "WS10M": "wind_speed_ms", "WS2M": "wind_2m_ms", "RH2M": "rel_humidity_pct",
    "PRECTOTCORR": "precip_mm", "PS": "pressure_kpa",
}


def load(path: Path = FILE, with_sun_only: bool = True) -> pd.DataFrame:
    skip = next(i for i, line in enumerate(open(path)) if line.startswith("YEAR"))
    d = pd.read_csv(path, skiprows=skip).replace(-999.0, np.nan)
    t = pd.to_datetime(d[["YEAR", "MO", "DY", "HR"]].set_axis(["year", "month", "day", "hour"], axis=1), utc=True)
    d.index = pd.DatetimeIndex(t + pd.Timedelta(minutes=30)).tz_convert("Asia/Tashkent")
    d = d.drop(columns=["YEAR", "MO", "DY", "HR"]).rename(columns=RENAME)
    if with_sun_only:
        d = d.dropna(subset=["ghi_wm2"])
    d["cloud_cover_okta"] = d["cloud_pct"] / 12.5  # for code that expects okta
    d["pressure_hpa"] = d["pressure_kpa"] * 10
    return d


def summers(d: pd.DataFrame, months=(5, 6, 7, 8, 9)) -> pd.DataFrame:
    return d[d.index.month.isin(months)]
