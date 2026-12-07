"""Sun-exposed rail area As(t) for the NASA POWER summers (May-Sep 2021-2026),
4 track directions, with the railtemp package's own geometry.
-> data/processed/sun_area_power_R65_az{0,45,90,135}.csv"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(az: int) -> str:
    import pytz
    from railtemp.railtemp import CNU, Rail, RailMaterial, WeatherData

    import nasa_power
    from run_cnu import STATION_LAT, STATION_LON, STATION_ELEVATION_M, rail_geometry_from_profile

    d = nasa_power.summers(nasa_power.load())
    d.index = d.index.tz_localize(None)  # railtemp localizes naive local time itself
    ca, cv, rv = rail_geometry_from_profile("R65")
    rail = Rail(name="R65", azimuth=float(az), lat=STATION_LAT, long=STATION_LON, elev=STATION_ELEVATION_M,
                cross_area=ca, convection_area=cv, radiation_area=rv, ambient_emissivity=0.5,
                material=RailMaterial(density=7850.0, solar_absort=0.8, emissivity=0.7))
    w = WeatherData(solar_radiation=d["dni_wm2"].rename("SR"), ambient_temperature=d["air_temp_c"].rename("Tamb"),
                    wind_velocity=d["wind_speed_ms"].rename("Wv"), timezone=pytz.timezone("Asia/Tashkent"))
    sim = CNU(rail=rail, weather=w)
    sim.run(Trail_initial=float(d["air_temp_c"].iloc[0]))
    out = ROOT / "data" / "processed" / f"sun_area_power_R65_az{az}.csv"
    sim.result[["As", "Sun_altitude", "Sun_azimuth"]].to_csv(out)
    return str(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        for p in ex.map(one, [0, 45, 90, 135]):
            print("saved", p, flush=True)
