"""
Cache the sun-exposed rail area As(t) for each track direction.

As depends only on time, place, rail profile and track direction - not on
the thermal settings - so it is computed once with the railtemp package
(its own shadow/projection geometry) and reused by src/rail_physics.py,
which can then run thousands of simulations in seconds (Monte Carlo,
climate scenarios, calibration).

    python tools/railtemp_cnu/cache_sun_area.py
-> data/processed/sun_area_R65_az{0,45,90,135}.csv  (columns: As, Sun_altitude, Sun_azimuth)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cnu import PROJECT_ROOT, load_weather  # noqa: E402

WEATHER = PROJECT_ROOT / "data" / "raw" / "tashkent_weather_2023-06-01_2026-01-01.csv"
AZIMUTHS = [0, 45, 90, 135]


def one(az: int) -> str:
    import pytz
    from railtemp.railtemp import CNU, Rail, RailMaterial, WeatherData

    from run_cnu import STATION_LAT, STATION_LON, STATION_ELEVATION_M, rail_geometry_from_profile

    df = load_weather(WEATHER)
    ca, cv, rv = rail_geometry_from_profile("R65")
    rail = Rail(name="R65", azimuth=float(az), lat=STATION_LAT, long=STATION_LON, elev=STATION_ELEVATION_M,
                cross_area=ca, convection_area=cv, radiation_area=rv, ambient_emissivity=0.5,
                material=RailMaterial(density=7850.0, solar_absort=0.8, emissivity=0.7))
    w = WeatherData(solar_radiation=df["cloudy_dni_wm2"].rename("SR"), ambient_temperature=df["air_temp_c"].rename("Tamb"),
                    wind_velocity=df["wind_speed_ms"].rename("Wv"), timezone=pytz.timezone("Asia/Tashkent"))
    sim = CNU(rail=rail, weather=w)
    sim.run(Trail_initial=float(df["air_temp_c"].iloc[0]))
    res = sim.result[["As", "Sun_altitude", "Sun_azimuth", "Tr_simu"]].rename(columns={"Tr_simu": "Tr_cnu_reference"})
    out = PROJECT_ROOT / "data" / "processed" / f"sun_area_R65_az{az}.csv"
    res.to_csv(out)
    return str(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        for p in ex.map(one, AZIMUTHS):
            print("saved", p)
