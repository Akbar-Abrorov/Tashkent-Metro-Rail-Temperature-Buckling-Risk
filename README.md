# Tashkent Metro: Rail Temperature and Heat Speed Restrictions

Can rail-temperature models built in Korea predict how hot the rails get on Tashkent's **elevated metro
lines**? And can local tuning fix them? The metro slows trains from 60 to 40 km/h when rails pass **+55 °C**.

## Main results (so far)

1. **The published model does not transfer to Tashkent.** With its Korean settings, the RailTemp/CNU model
   (Hong et al. 2019) never puts Tashkent rails above **50.8 °C** (summers 2023–2025). That holds even on 42–43 °C days.
   But Tashkent Metro reported rails **above 55 °C** at air 40–44 °C (July 2026) and **65 °C** on 22 July 2022.
   The model is **≈10–15 °C too low** in exactly the range that triggers speed restrictions.
2. **Realistic settings alone can't close the gap.** We tested 24 realistic setting combinations. Even the hottest
   one only reaches a mean of 55.6 °C on ≥41 °C days. Some heat source the model leaves out matters in Tashkent, most likely the hot concrete viaduct deck
   and diffuse/reflected sunlight.
3. **Local tuning.** One lumped correction (solar input × 1.26, plus the hottest realistic settings and the R65 rail)
   brings ≥41 °C days to ~60 °C, which matches the metro's reports. The tuned model predicts rails above 55 °C on **~30–60 days
   per summer**, between 11:00 and 18:00 (peak at 14:00). That's consistent with the metro's "every day until 18:00" restriction. Track direction shifts
   the peak by 1–3 °C.
4. **The Korean ML recipe works on Tashkent data.** Adding the Korean team's sun features (TSI, sun azimuth, sun altitude)
   cuts the error from ~4.3 °C to ~1.1 °C (validation) for every model. On the final test period the
   best models (neural net, XGBoost) reach RMSE ≈ 0.8 °C. They catch ~85% of the hours above 55 °C.

**Main limitation.** No measured Tashkent rail temperatures exist yet. The tuning rests on two reported events, so the ML
results measure how well ML copies the tuned physical model, not real-world accuracy.
See `docs/for_the_paper.md`.

## Project map

| Folder / file | What it is |
|---|---|
| `notebooks/01_data_and_events.ipynb` | Weather data, metro heat events, speed rule, R65 rail. **Start here.** |
| `notebooks/02_physical_model_tuning.ipynb` | Does the Korean physical model work in Tashkent? Local tuning, risk by summer |
| `notebooks/03_korean_recipe_ml.ipynb` | The Korean lab's ML course (SVM / RF + sun features), plus XGBoost and a neural net |
| `docs/for_the_paper.md` | Results, numbers and suggested text for each paper section |
| `docs/email_to_korean_team.md` | Draft email asking Prof. Cho's lab for their measured data |
| `data/raw/` | Real hourly weather, Tashkent station 38457 (Meteostat), Jun 2023 – Jan 2026 |
| `data/events/` | Metro heat speed-restrictions with dates and sources; the 55/60/65/70 °C rule |
| `data/rail_profiles/R65.csv` | R65 rail cross-section (from `tools/railtemp_cnu/make_r65_profile.py`) |
| `data/processed/railtemp_calibrated_R65_az*.csv` | Tuned model output for 4 track directions (0 = N–S, 90 = E–W) |
| `tools/railtemp_cnu/run_cnu.py` | Runs the RailTemp/CNU physical model (`--calibrated` uses the Tashkent tuning) |
| `tools/railtemp_cnu/calibrate.py`, `calibrate_gain.py` | Local tuning, step 1 (realistic settings) and step 2 (one correction factor) |
| `src/tashkent_risk.py` | Hours/days above 55/60/65/70 °C, comparison with reported events, plots |
| `src/korean_recipe.py` | ML code for notebook 3 |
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

To redo everything from scratch (about 20 minutes):

```bash
python tools/railtemp_cnu/make_r65_profile.py   # R65 rail outline
python tools/railtemp_cnu/calibrate.py          # tuning step 1 (~12 min)
python tools/railtemp_cnu/calibrate_gain.py     # tuning step 2 (~4 min)
python src/tashkent_risk.py                     # 4 track directions + risk tables + plots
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
