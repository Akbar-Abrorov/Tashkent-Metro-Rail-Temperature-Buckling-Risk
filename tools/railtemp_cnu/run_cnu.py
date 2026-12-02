"""
Run the REAL published RailTemp/CNU transient rail-temperature model
(github.com/aryvini/railtemp, GPL-3.0) against the real Tashkent weather data,
and cache its output as a CSV for the main pipeline to consume.

WHY A SEPARATE SCRIPT + VENV: the `railtemp` package requires Python <3.14;
this project's main venv is 3.14. Run this script ONLY with the interpreter in
`.venv-railtemp/` (created once via:
    /opt/homebrew/bin/python3.13 -m venv .venv-railtemp
    .venv-railtemp/bin/pip install "railtemp @ git+https://github.com/aryvini/railtemp.git" pytz
), e.g.:
    .venv-railtemp/bin/python tools/railtemp_cnu/run_cnu.py

USAGE:
    .venv-railtemp/bin/python tools/railtemp_cnu/run_cnu.py [weather_csv]

Defaults to the 3-month summer 2023 file; pass the 2.5-year file explicitly
to run over the full range (in practice this takes only ~30s per ~22k rows
on this machine -- the per-row Python loop turned out not to be a scaling
problem for an hourly dataset of this size).

WHERE THIS MODEL APPLIES:
Solar rail heating only matters on EXPOSED track. Tashkent Metro's exposed
track is the elevated "30 Years of Independence" line (the ring / Circle
Line, in service since Aug 2020, fully reopened 1 Nov 2025 after rail and
sleeper replacement) and the elevated Sergeli line (Dec 2020). The metro
itself slows trains there when rails pass +55 C (see
data/events/tashkent_metro_heat_events.csv). The underground lines are out
of scope.

MODELING CHOICES (all documented, none hidden):
- Rail profile: R65 by default (data/rail_profiles/R65.csv, built by
  make_r65_profile.py): 1520 mm Russian-standard track commissioned by
  Uzbekistan Railways, whose standard rail is GOST R65. UIC60 (bundled with
  the package) is still available via --profile UIC60 for comparison. `cross_area` (steel
  cross-sectional area) and `convection_area`/`radiation_area` (exposed
  surface area per 1 m of rail) are computed directly from the UIC60 profile
  coordinates shipped with the package (shoelace polygon area / polygon
  perimeter), not guessed constants.
- Track azimuth (90 deg) and ambient_emissivity (0.5, the value used in the
  package's own worked example) are assumptions, deliberately NOT derived
  from a specific real segment: the one line this model is physically
  relevant to (the Circle Line, above) is a ring, so by design its azimuth
  varies continuously over the full 0-360 deg range as it curves around the
  city -- no single "real" azimuth exists for "the Tashkent Metro track" to
  look up. 90 deg is used as an arbitrary representative midpoint; see
  tools/railtemp_cnu/sensitivity.py / outputs/plots/model_a_sensitivity.png
  for how much this specific choice matters (answer: a lot -- mean
  deviation up to ~1.2 C, max ~6 C across the 0-180 deg range in the 3-month
  test window). `RailMaterial` absorptivity (0.8) and emissivity (0.7)
  match the literature defaults already used in src/physical_model.py, for
  comparability between the two physical models.
- Solar input is `clearsky_dni_wm2` (direct normal irradiance), NOT
  `clearsky_ghi_wm2`. The CNU model's sun-exposed area (`As`) is already the
  beam-projected area (profile shadow x sin(solar elevation)), so multiplying
  it by GHI would double-count the elevation-angle geometry. This is an easy
  mistake to make silently; call it out explicitly.
- `clearsky_dni_wm2` is further reduced by REAL OBSERVED CLOUD COVER
  (`cloud_cover_okta`) before use, via the Kasten & Czeplak (1980)
  clearness-index formula Kc(N) = 1 - 0.75*(N/8)^3.4 (same formula/source as
  src/cloud_adjustment.py, reproduced here since this script runs in a
  separate venv and can't import from src/). That formula was derived for
  GHI, not DNI specifically -- applying it to DNI directly is a stated
  approximation (real clouds attenuate direct beam more selectively than
  this implies), not a validated cloud-opacity partitioning model. See
  README.md "Known limitations."
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import railtemp.railtemp as _rt
from railtemp.railtemp import CNU, Rail, RailMaterial, WeatherData
from railtemp.utils import load_section_coordinates as _pkg_load_section_coordinates

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_PROFILE_DIR = PROJECT_ROOT / "data" / "rail_profiles"


def load_section_coordinates(name: str) -> pd.DataFrame:
    """Project profiles (data/rail_profiles/<name>.csv, e.g. R65) first,
    then the railtemp package's bundled UIC profiles."""
    local = LOCAL_PROFILE_DIR / f"{name}.csv"
    if local.exists():
        return pd.read_csv(local)
    return _pkg_load_section_coordinates(name)


# railtemp's Rail class loads its outline by name through this function;
# point it at the version above so local profiles like R65 work too.
_rt.load_section_coordinates = load_section_coordinates
DEFAULT_RAW_WEATHER_CSV = PROJECT_ROOT / "data" / "raw" / "tashkent_weather_2023-06-01_2023-09-01.csv"

STATION_LAT = 41.2667
STATION_LON = 69.2667
STATION_ELEVATION_M = 489
STATION_TZ = "Asia/Tashkent"

RAIL_PROFILE_NAME = "R65"
TRACK_AZIMUTH_DEG = 90.0  # assumption: east-west orientation, unknown for this corridor
AMBIENT_EMISSIVITY = 0.5  # assumption: same value used in the package's own worked example
SOLAR_ABSORPTIVITY = 0.8  # matches src/physical_model.py DEFAULT_ABSORPTIVITY
RAIL_EMISSIVITY = 0.7  # matches the railtemp package's own example material


def kasten_czeplak_transmittance(cloud_okta: pd.Series) -> pd.Series:
    """Kc(N) = 1 - 0.75 * (N/8)^3.4 (Kasten & Czeplak 1980). Reproduced here
    (identical to src/cloud_adjustment.py) since this script runs in the
    separate railtemp venv and can't import from src/."""
    n = cloud_okta.clip(0.0, 8.0)
    return 1.0 - 0.75 * (n / 8.0) ** 3.4


def polygon_area_and_perimeter(x: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Shoelace area and perimeter of a closed 2D polygon given in order."""
    x_next = np.roll(x, -1)
    z_next = np.roll(z, -1)
    area = 0.5 * abs(np.sum(x * z_next - x_next * z))
    perimeter = float(np.sum(np.hypot(x_next - x, z_next - z)))
    return area, perimeter


FOOT_WIDTH_M = 0.150  # R65 and UIC60 both have a 150 mm foot


def rail_geometry_from_profile(name: str, exclude_foot_base: bool = False) -> tuple[float, float, float]:
    """Compute (cross_area, convection_area, radiation_area) for a 1 m rail
    segment directly from the package's bundled cross-section coordinates,
    instead of guessing or copying another profile's numbers.
    """
    profile = load_section_coordinates(name)
    one_side = profile[profile["Y"] == profile["Y"].iloc[0]]
    area, perimeter = polygon_area_and_perimeter(
        one_side["X"].to_numpy(dtype=float), one_side["Z"].to_numpy(dtype=float)
    )
    # Perimeter x 1 m length = exposed surface area per 1 m of rail, used for
    # both convective and radiative exchange.
    if exclude_foot_base:
        # The underside of the foot sits on pads/sleepers, so it exchanges
        # little heat with the air. Used as a local-tuning option.
        perimeter -= FOOT_WIDTH_M
    return area, perimeter, perimeter


def load_weather(raw_weather_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_weather_csv, index_col=0, parse_dates=True)
    # The CSV index is already tz-aware local time (+05:00); railtemp's own
    # __fetch_solar_data() calls tz_localize(tz) itself and errors on an
    # already-tz-aware index, so hand it naive local timestamps instead.
    df.index = df.index.tz_localize(None)
    # Real observed cloud cover now reduces the clear-sky DNI fed into the
    # simulation -- see kasten_czeplak_transmittance()'s docstring above.
    kc = kasten_czeplak_transmittance(df["cloud_cover_okta"])
    df["cloudy_dni_wm2"] = df["clearsky_dni_wm2"] * kc
    df["cloudy_ghi_wm2"] = df["clearsky_ghi_wm2"] * kc
    return df


def simulate(
    df: pd.DataFrame,
    *,
    profile_name: str = RAIL_PROFILE_NAME,
    azimuth_deg: float = TRACK_AZIMUTH_DEG,
    ambient_emissivity: float = AMBIENT_EMISSIVITY,
    solar_absorptivity: float = SOLAR_ABSORPTIVITY,
    rail_emissivity: float = RAIL_EMISSIVITY,
    exclude_foot_base: bool = False,
    wind_factor: float = 1.0,
    solar_input: str = "dni",
    solar_gain: float = 1.0,
    quiet: bool = False,
) -> pd.Series:
    """Run the CNU transient simulation for one parameter combination.
    Returns a Series of rail_temp_cnu_c indexed by (naive local) timestamp.
    Exposed as a function (not just the CLI `main()` below) so
    sensitivity.py can call it repeatedly with different parameters without
    re-deriving rail geometry or re-parsing weather each time."""
    cross_area, convection_area, radiation_area = rail_geometry_from_profile(profile_name, exclude_foot_base)

    material = RailMaterial(density=7850.0, solar_absort=solar_absorptivity, emissivity=rail_emissivity)
    rail = Rail(
        name=profile_name,
        azimuth=azimuth_deg,
        lat=STATION_LAT,
        long=STATION_LON,
        elev=STATION_ELEVATION_M,
        cross_area=cross_area,
        convection_area=convection_area,
        radiation_area=radiation_area,
        ambient_emissivity=ambient_emissivity,
        material=material,
    )

    # solar_input="ghi" feeds cloud-adjusted GLOBAL horizontal irradiance,
    # which is what the original CNU papers measured with a pyranometer;
    # "dni" (default, earlier choice) feeds the direct beam only.
    sr_col = {"dni": "cloudy_dni_wm2", "ghi": "cloudy_ghi_wm2"}[solar_input]
    # wind_factor scales the 10 m station wind down to rail level
    # (wind near the deck is slower than at the 10 m mast).
    weather = WeatherData(
        # solar_gain: lumped local-calibration factor on the solar input
        # (1.0 = model as published); see tools/railtemp_cnu/calibrate_gain.py.
        solar_radiation=(df[sr_col] * solar_gain).rename("SR"),
        ambient_temperature=df["air_temp_c"].rename("Tamb"),
        wind_velocity=(df["wind_speed_ms"] * wind_factor).rename("Wv"),
        timezone=pytz.timezone(STATION_TZ),
    )

    initial_temp_c = float(df["air_temp_c"].iloc[0])
    if not quiet:
        print(f"Running CNU (azimuth={azimuth_deg}, ambient_emissivity={ambient_emissivity}, "
              f"Trail_initial={initial_temp_c:.2f} C)...")
    start = time.time()
    sim = CNU(rail=rail, weather=weather)
    sim.run(Trail_initial=initial_temp_c)
    if not quiet:
        print(f"  finished in {time.time() - start:.1f}s")

    result = sim.result["Tr_simu"].rename("rail_temp_cnu_c")
    result.index.name = "time"
    return result


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("weather_csv", nargs="?", default=str(DEFAULT_RAW_WEATHER_CSV))
    ap.add_argument("--profile", default=RAIL_PROFILE_NAME)
    ap.add_argument("--azimuth", type=float, default=TRACK_AZIMUTH_DEG)
    ap.add_argument("--absorptivity", type=float, default=SOLAR_ABSORPTIVITY)
    ap.add_argument("--ambient-emissivity", type=float, default=AMBIENT_EMISSIVITY)
    ap.add_argument("--exclude-foot-base", action="store_true")
    ap.add_argument("--wind-factor", type=float, default=1.0)
    ap.add_argument("--solar-input", choices=["dni", "ghi"], default="dni")
    ap.add_argument("--solar-gain", type=float, default=1.0)
    ap.add_argument("--calibrated", action="store_true",
                    help="use the settings saved in outputs/calibration_tashkent.json")
    ap.add_argument("--out", default=None, help="output CSV (default: data/processed/railtemp_cnu_baseline_<range>.csv)")
    args = ap.parse_args()

    raw_weather_csv = Path(args.weather_csv)
    if not raw_weather_csv.exists():
        sys.exit(f"Missing weather CSV: {raw_weather_csv}. Run src/fetch_weather.py first.")
    out_csv = Path(args.out) if args.out else (
        PROJECT_ROOT / "data" / "processed"
        / f"railtemp_cnu_baseline_{raw_weather_csv.stem.removeprefix('tashkent_weather_')}.csv"
    )

    print(f"Loading weather data from: {raw_weather_csv}")
    df = load_weather(raw_weather_csv)
    print(f"Loaded {len(df)} hourly rows, {df.index.min()} to {df.index.max()}")
    cross_area, convection_area, _ = rail_geometry_from_profile(args.profile, args.exclude_foot_base)
    print(f"{args.profile}: cross_area={cross_area * 1e4:.2f} cm^2, exposed perimeter={convection_area:.3f} m")

    params = dict(
        profile_name=args.profile, azimuth_deg=args.azimuth,
        solar_absorptivity=args.absorptivity, ambient_emissivity=args.ambient_emissivity,
        exclude_foot_base=args.exclude_foot_base, wind_factor=args.wind_factor,
        solar_input=args.solar_input, solar_gain=args.solar_gain,
    )
    if args.calibrated:
        import json
        cal = json.loads((PROJECT_ROOT / "outputs" / "calibration_tashkent.json").read_text())
        params.update(cal["simulate_params"])
        params["azimuth_deg"] = args.azimuth
    print("Settings:", params)
    result = simulate(df, **params)
    print(result.describe().round(2).to_string())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_frame().to_csv(out_csv)
    print(f"Saved RailTemp/CNU output to: {out_csv}")


if __name__ == "__main__":
    main()
