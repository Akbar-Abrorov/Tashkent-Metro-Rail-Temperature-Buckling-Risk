# Tashkent Metro: Rail Temperature and Heat Speed Restrictions

> **Current version: v6** (December 2026). The paper, the code and all numbers below are from v6.
> Older versions (v3-v5) are kept for history; see "Version history" at the end.

The Tashkent Metro slows trains on its elevated lines from 60 to 40 km/h when the rail passes **55 °C**.
This project tests whether a published rail-temperature model (CNU, Hong et al. 2019/2021) works on Tashkent's
concrete viaducts, builds a viaduct model, calibrates it on the restriction days reported by the metro, and
uses it for restriction statistics, machine-learning emulators and a forecast-based early warning.

## Main results (v6)

1. **The published CNU model (M0) does not transfer:** it is 10-15 °C too cold and misses all 8 reported restriction days.
2. **Viaduct model M1** (diffuse light, cold sky, 1-D concrete slab deck that heats and reflects onto the rail,
   sky-view share from the R65 geometry) fixes the bias with plausible parameters
   (rail absorptivity 0.89, deck absorptivity 0.65, wind factor 0.49).
   Calibrated on 2022 only, it predicts every 2026 restriction day (P > 0.99); the reported 65 °C is inside its interval.
3. **Falsification test (Portugal, ground-level track):** the viaduct-only terms over-predict there, so they are site-specific.
4. **Restriction frequency:** median 44 days per summer (90 % interval 12-90), about +10 days per °C of warming;
   all hot hours end before 18:00. NW-SE sections heat most often (map in `outputs/v6/figures/fig_v6_map.png`).
5. **ML emulators** (train 2022-2024, test 2021/2025/2026, leave-one-year-out tuning, 5 seeds, block bootstrap,
   Diebold-Mariano tests): RMSE 0.54-0.88 °C with satellite irradiance; features matter more than the algorithm;
   a random hourly split understates the error by up to 19 %.
6. **Early warning with real archived forecasts (Open-Meteo):** one day ahead, hit rate > 90 % with false-alarm ratio 0.25-0.35.

**Main limitation:** no measured Tashkent rail temperatures yet; all ML scores measure agreement with the physical model.

## What is current (v6)

| Path | What it is |
|---|---|
| `paper/` | MDPI LaTeX paper (`main.tex` + `body.tex` + `appendix.tex` + `refs.tex`). Compile: `pdflatex main.tex` twice, or upload the folder to Overleaf. `build_refs.py` rebuilds `refs.tex` from the citations. |
| `src/rail_physics.py` | Published CNU model **M0** (and the v4 helpers, NASA POWER loader). |
| `src/rail_physics_v6.py` | Viaduct model **M1**: R65 geometry, slab deck, rail heat balance. |
| `src/ml_v6.py` | ML emulators, bootstrap CIs, Diebold-Mariano tests, baselines, leakage check. |
| `src/make_figures_v6.py` | All 7 v6 figures of the paper. |
| `notebooks/v6_analysis.ipynb` | Calibration, sensitivity, restriction frequency, bias check, OSM segments, thermal force, early warning (all v6 runs with outputs). |
| `outputs/v6/` | All v6 result tables (`v6_*.csv`), `ml_v6/`, `figures/`, `intermediate/` (calibration samples, weights, OSM segments, ML target). |
| `data/raw/` | NASA POWER, station (Meteostat), Portugal example day, `forecasts/` (Open-Meteo previous runs 2024-2026), `osm/` (Overpass export). |

### Reproduce

```bash
pip install -r requirements.txt
python src/make_figures_v6.py                       # 7 figures -> outputs/v6/figures
python src/ml_v6.py outputs/v6/intermediate/v6_target_M1_2022.csv outputs/v6/ml_v6   # ~10 min
cd paper && pdflatex main.tex && pdflatex main.tex
```

Which file makes which part of the paper:

| Paper | Source |
|---|---|
| Fig. 3 posterior, Fig. 5 events, Tables 3-5 | `notebooks/v6_analysis.ipynb` -> `outputs/v6/v6_event_predictions.csv`, `v6_calibration_sensitivity.csv`, `v6_posterior_summary.csv` |
| Table 6 Portugal test | `outputs/v6/v6_portugal_test.csv` |
| Fig. 6-7, Tables 7-8 (frequency, map, force) | `v6_risk_by_summer.csv`, `v6_risk_summer_mean_2021_2025.csv`, `v6_risk_by_azimuth.csv`, `v6_thermal_force_margin.csv` |
| Fig. 8, Tables 9-11 (ML) | `src/ml_v6.py` -> `outputs/v6/ml_v6/` |
| Fig. 9, Table 12 (warning) | `outputs/v6/v6_early_warning_real_forecasts.csv` |

## Version history

- **v6 (Dec 2026):** slab-deck model replaces the empirical deck coefficient beta; geometric F_up; 5000-sample calibration
  with sensitivity tests; Portugal falsification test; NASA vs station bias check; OSM segment map; thermal force;
  ML with seeds, bootstrap CIs and DM tests; early warning on real Open-Meteo forecasts; MDPI paper.
  Restriction days changed from ~17 (v4/v5) to ~44 per summer, and the June days moved from "preventive" to "borderline".
- **v5:** year-blocked ML (train 2022-2024, test 2021/2025/2026) on the v4 target (`src/ml_v5.py`, `outputs/ml_v5_*`).
- **v4:** event calibration with NASA POWER and the empirical deck term (`src/calibrate_v4.py`, notebook 07).
- **v3 and earlier:** extended physics, Hong 2021 replication, first early-warning tests (notebooks 01-06).

---

# Earlier README (v4, kept for history)


Can rail-temperature models built in Korea predict how hot the rails get on Tashkent's **elevated metro
lines**? And can local tuning fix them? The metro slows trains from 60 to 40 km/h when rails pass **+55 °C**.

## Main results (so far)

1. **The published model doesn't transfer to Tashkent.** With its Korean settings, the RailTemp/CNU model
   (Hong et al. 2019) peaks at **47.8 °C** on average on days with air ≥ 41 °C and never passes 55 °C. Tashkent Metro reported
   rails **above 55 °C** at air 40–44 °C (July 2026) and **65 °C** on 22 July 2022. The model is ≈ 10–15 °C too low.
2. **Missing physics explains most of the gap.** Adding diffuse light, a cold sky and the **hot concrete viaduct deck**
   (model v3, Monte Carlo over plausible settings) lifts hot-day peaks to **56.8 °C (90 % range 54–60)**, with no fudge
   factor. Reaching the reported ~60 °C needs a hot deck and calm air at rail level. Those are the first things to measure.
3. **Restrictions are a regular summer event:** ≈ **15 days per summer above 55 °C (range 3–37)** today. That rises to
   ≈ 19 with +1 °C and ≈ 26 with +2 °C of summer warming.
4. **The Korean ML method replicates well in Tashkent.** Following Hong et al. (2021) step by step (XGBoost, SVM, RF, ANN,
   PR2; GridSearchCV; 70/30 × 5), XGBoost reaches R² = 0.96 above 40 °C (paper: 0.94). The solar features are essential:
   without them, hot-range R² goes negative (paper: falls to 0.72).
5. **Early warning works.** With simulated forecasts up to 64 h ahead, warning at 53 °C (a 2 °C margin) catches
   ~80–87 % of restriction days. The rail is above 55 °C for only 25–90 h per summer, but the metro's blanket rule
   restricts 5–8× longer, costing up to ~11 min per end-to-end trip on the ring line.

6. **Checked against the real restriction days** (NASA POWER satellite sunlight + weather, 2021-2026). The published
   model misses all eight reported days. Model **v4** is calibrated on the reported July days. Calibrated on 2022 alone,
   it predicts every 2026 restriction day (probability > 55 C: 0.95-1.00), and it gives 60 C (57-64) for the 65 C report.
   The two June restrictions stay at about 52 C, so they look preventive. v4 gives **~17 restriction days per summer
   (6-31)**, ~23 with +1 C and ~32 with +2 C. With satellite sunlight, ML errors halve (RMSE 0.67-0.96 C, R2 above 40 C = 0.97),
   and every model flags the four real 2026 days. On a measured day in Portugal, the published physics is within ~1 C at
   the peak (RMSE 2.7 C), so the physics is sound and the Tashkent gap comes from the setting. See notebook 07.

**Main limitation.** No measured Tashkent rail temperatures exist yet. The tuning rests on reported events, so the ML
results measure agreement with the tuned physical model, not real-world accuracy.
See `docs/for_the_paper.md`.

## Project map

| Folder / file | What it is |
|---|---|
| `notebooks/01_data_and_events.ipynb` | Weather data, metro heat events, speed rule, R65 rail. **Start here.** |
| `notebooks/02_physical_model_tuning.ipynb` | Does the Korean physical model work in Tashkent? Local tuning, risk by summer |
| `notebooks/03_korean_recipe_ml.ipynb` | The Korean lab's ML course (SVM / RF + sun features), plus XGBoost and a neural net |
| `notebooks/04_extended_physics_uncertainty.ipynb` | Missing physics (hot deck, sky, diffuse), Monte Carlo ranges, climate scenarios |
| `notebooks/05_hong2021_replication.ipynb` | Step-by-step replication of Hong et al. (2021) on Tashkent data |
| `notebooks/06_early_warning_and_impact.ipynb` | Day-ahead warnings (TSLAM-style) and passenger impact |
| `notebooks/07_real_world_validation_v4.ipynb` | **Real-world checks**: measured day (Portugal), the 8 reported restriction days, model v4, ML with satellite sun |
| `docs/for_the_paper.md` | Results, numbers and suggested text for each paper section |
| `docs/literature_review.md` | Literature review draft with references |
| `docs/email_to_korean_team.md` | Draft email asking Prof. Cho's lab for their measured data |
| `data/raw/` | Real hourly weather, Tashkent station 38457 (Meteostat), Jun 2023 – Jan 2026 |
| `data/events/` | Metro heat speed-restrictions with dates and sources; the 55/60/65/70 °C rule |
| `data/rail_profiles/R65.csv` | R65 rail cross-section (from `tools/railtemp_cnu/make_r65_profile.py`) |
| `data/processed/railtemp_calibrated_R65_az*.csv` | Model v2 (correction factor) for 4 track directions (0 = N–S, 90 = E–W) |
| `data/processed/rail_v3_R65_az*.csv` | Model v3 (extended physics, main model) for 4 track directions |
| `tools/railtemp_cnu/run_cnu.py` | Runs the RailTemp/CNU physical model (`--calibrated` uses the Tashkent tuning) |
| `tools/railtemp_cnu/calibrate.py`, `calibrate_gain.py` | Local tuning, step 1 (realistic settings) and step 2 (one correction factor) |
| `src/tashkent_risk.py` | Hours/days above 55/60/65/70 °C, comparison with reported events, plots |
| `src/korean_recipe.py` | ML code for notebook 3 |
| `src/rail_physics.py` | Fast CNU heat balance (matches railtemp to 0.0002 °C) + Tashkent extension (v3) |
| `src/physics_uncertainty.py` | Monte Carlo tuning, model v3 outputs, climate scenarios |
| `src/hong2021_replication.py`, `run_hong2021.py` | Hong et al. (2021) replication |
| `src/early_warning.py`, `passenger_impact.py` | Forecast warnings; delay estimate |
| `src/nasa_power.py` | Loads NASA POWER hourly satellite sunlight + weather (`data/raw/nasa_power_hourly_*.csv`) |
| `src/event_validation.py` | Published model and v3 on the reported restriction days |
| `src/calibrate_v4.py`, `v4_risk.py`, `ml_v4.py` | Model v4 calibrated on reported days + cross-check; risk 2021-2026 + climate; ML with satellite features |
| `third_party/cheolj/` | The Korean lab's sun-feature code (MIT license) |
| `outputs/` | All result tables (`*.csv`, `calibration_tashkent.json`) and `plots/` |
| `src/pipeline.py` etc. | Version 1 of the pipeline (untuned model); see `docs/pipeline_v1_details.md` |

## How to run (Mac)

```bash
cd ~/Desktop/Tashkent-Metro-Rail-Temperature-Buckling-Risk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # railtemp needs Python 3.10-3.13
jupyter notebook notebooks/                 # open 01, 02, 03 in order
```

To redo everything from scratch (about 1 hour):

```bash
python tools/railtemp_cnu/make_r65_profile.py   # R65 rail outline
python tools/railtemp_cnu/calibrate.py          # tuning step 1 (~12 min)
python tools/railtemp_cnu/calibrate_gain.py     # tuning step 2 (~4 min)
python src/tashkent_risk.py                     # model v2: 4 track directions + risk tables + plots
python tools/railtemp_cnu/cache_sun_area.py     # sun-exposed rail area per direction (~3 min)
python src/physics_uncertainty.py               # model v3 + Monte Carlo + climate (~20 min)
python src/run_hong2021.py                      # Hong et al. replication (~15 min)
python src/early_warning.py && python src/passenger_impact.py
python tools/railtemp_cnu/cache_sun_area_power.py   # sun-exposed area for NASA POWER summers (~4 min)
python src/event_validation.py && python src/calibrate_v4.py && python src/v4_risk.py && python src/ml_v4.py
python tools/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

New weather (e.g. summer 2026 or 2021–2022, to test against the reported events directly):
`python src/fetch_weather.py --start 2021-06-01 --end 2026-11-01`, then rerun the steps above.

## Where the model applies

The physics only applies to **exposed** track:
- the elevated **30 Years of Independence line** (ring / Circle Line): in service since Aug 2020, rails and sleepers
  replaced Jun–Oct 2025, fully reopened 1 Nov 2025
- the elevated **Sergeli line**: since Dec 2020

The underground lines are out of scope.

## Sources

- Hong, S., Park, C., & Cho, S. (2021). A Rail-Temperature-Prediction Model Based on Machine Learning. *Sensors* 21(13), 4606.
- RailTemp/CNU model: https://github.com/aryvini/railtemp (GPL-3.0)
- Korean lab course: https://github.com/CheolJ/rail_temperature_prediction_amledu (MIT)
- Weather: Meteostat, station 38457 (Tashkent)
- Metro events: see `source_url` in `data/events/tashkent_metro_heat_events.csv` (gazeta.uz, kun.uz, spot.uz, daryo.uz, qalampir.uz, podrobno.uz)
