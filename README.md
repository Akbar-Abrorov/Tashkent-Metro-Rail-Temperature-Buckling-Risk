# Tashkent Metro: Rail Temperature and Heat Speed Restrictions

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
