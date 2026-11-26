# For the paper: results, numbers and suggested text

Every number here comes from a file in `outputs/`, so you can check it.

## 1. Fix the title and research question

The current draft says "rail-**defect** detection". This project is about rail **temperature**
prediction (defect detection means finding cracks with cameras or ultrasound, which is a different field).
Suggested:

- **Title:** *Rail-Temperature Prediction for Tashkent Metro's Elevated Lines: Benchmarking a Korean Model and the Effect of Local Tuning*
- **RQ1:** How accurately does an existing rail-temperature model (Hong et al.) predict rail temperatures on
  Tashkent's elevated metro lines, compared with what the metro reports?
- **RQ2:** Does local tuning (rail type, local conditions, calibration) make it usable for predicting speed restrictions?
- **RQ3:** Can the Korean machine-learning recipe reproduce the tuned model from weather data alone?

## 2. Introduction, extra sentences your teacher asked for (Hong et al. 2021)

> Hong, Park and Cho (2021) built a rail-temperature prediction model for Korean railways using machine learning.
> They measured rail temperature at a test track and trained models on weather-agency data. Adding
> sun-position and solar-irradiance features made the predictions much more accurate, especially for rails hotter
> than 40 °C. The model is intended to warn operators in advance of train-speed restrictions. Their group also published
> the physical heat-balance model (Hong et al. 2019, implemented as RailTemp/CNU) that this study tests in Tashkent.

## 3. Data and provenance (Methods)

- **Weather:** hourly observations, Tashkent station WMO 38457 (Meteostat), 1 Jun 2023 – 1 Jan 2026,
  22,681 hours, no gaps (`outputs/weather_audit.md`). Days with air ≥ 40 °C: 11 (2023), 9 (2024), 17 (2025).
- **Metro reports:** 9 dated events from 2021–2026 with sources (`data/events/tashkent_metro_heat_events.csv`).
  Official rule: rail > 55 °C → slow down; ≤ 60 °C → 40 km/h; ≤ 65 °C → 25 km/h; ≥ 70 °C → stop.
  Reported values: 65 °C on 22 Jul 2022; > 55 °C from 15 Jul 2026 (air 40–44 °C).
- **Rail:** R65 (GOST R 51685-2013), assumed because the elevated line is 1520 mm track commissioned by Uzbekistan
  Railways. No public specification for the metro itself was found, so **state this as an assumption**.
- **Study area:** elevated 30 Years of Independence (ring) line and Sergeli line. Rails and sleepers on the ring line
  were replaced Jun–Oct 2025 (line closed), so there was no summer-2025 service on most of it.

## 4. Physical model and local tuning (Methods + Results)

- Model: RailTemp/CNU transient heat balance (solar gain − convection − radiation, with rail heat capacity), hourly.
- **Result 1, the model as published does not transfer.** Highest simulated rail temperature over three summers: **50.8 °C**.
  It never passes 55 °C, even on the 16 days with air ≥ 41 °C (mean rail max there: 47.8 °C).
  The metro reported > 55 °C and 65 °C at similar air temperatures, so the model is ≈ 10–15 °C too low
  (`outputs/event_check.csv`, `outputs/plots/calibration_effect.png`).
- **Result 2, realistic settings are not enough.** 24 combinations (absorptivity 0.80/0.90/0.95; underside cooled or not;
  rail-level wind ×1.0/×0.6; direct vs global sunlight). Best: mean 55.6 °C on ≥ 41 °C days, max 59.1 °C
  (`outputs/calibration_grid.csv`). Likely missing heat sources: the hot concrete viaduct deck radiating onto the rail
  (the model assumes surroundings at air temperature), and diffuse/reflected sunlight.
- **Result 3, tuned model.** Best settings plus one solar-gain factor **G = 1.26**, fitted so that ≥ 41 °C days average
  60 °C (`outputs/calibration_tashkent.json`). Model at reported event conditions: 60.7 °C (air 41.5 °C),
  64.0 °C (air 44.3 °C), versus reported > 55 °C. For 22 Jul 2022 (reported 65 °C) the tuned model gives about 60–61 °C,
  so it may still be a few degrees low on the hottest days.
- **Result 4, what the tuned model says about restrictions** (`outputs/risk_by_summer.csv`):
  rails above 55 °C on **28–64 days per summer** depending on track direction, between 11:00 and 18:00 (peak 14:00),
  mostly June–August. Above 60 °C: 1–14 days. Above 65 °C: at most 1 day. Never 70 °C.
  North–south and NW–SE segments run hottest, so on a ring line some segments reach the limit before others.

## 5. Machine learning (Methods + Results)

Recipe from the Korean lab's course (CheolJ handouts 2–3): weather features → SVM / Random Forest, scaling, plus sun
features (TSI, azimuth, altitude). We added XGBoost and a neural net (MLP), and split the data by time 60/20/20 instead of
randomly (random splits leak neighbouring hours into training).

Validation RMSE (°C), best scaling (`outputs/korean_recipe_validation.csv`):

| Model | Weather only | Weather + sun |
|---|---|---|
| SVM | 4.40 | 1.23 |
| Random Forest | 4.35 | 1.32 |
| XGBoost | 4.23 | 1.08 |
| Neural net (MLP) | 4.12 | 1.11 |

- Sun features cut the error by about **75%** for every model, the same conclusion as the Korean study.
- Scaling does not matter for Random Forest. For SVM it does (RMSE 5.09 without scaling vs 1.27 with it, with sun features).
- **Final test** (2025-06-26 → 2026-01-01, never seen in training; `outputs/korean_recipe_test.csv`):
  MLP RMSE 0.78 °C, XGBoost 0.81, Random Forest 0.95, SVM 0.97; R² ≥ 0.995.
  Catching hours above 55 °C (70 such hours in the test period): MLP recall 0.86 / precision 0.88, XGBoost 0.84 / 0.82.
- Most important features (Random Forest): air temperature 0.86, sun altitude 0.10, sun azimuth 0.02, cloud cover 0.01.

## 6. Limitations (say these plainly)

1. **No measured Tashkent rail temperatures.** The tuning uses two reported events (one with an approximate air
   temperature). G = 1.26 is a lumped correction, not a physical constant.
2. ML accuracy here is **agreement with the tuned physical model**, not real-world accuracy.
3. Weather is from one station (airport), not at the track. Rail type (R65) and track directions are assumptions.
4. The weather data does not cover the 2021, 2022 and 2026 event days. Downloading weather for those dates would let the
   model be checked against them directly (`python src/fetch_weather.py --start 2021-06-01 --end 2026-11-01`).
5. News reports give speed-restriction start dates, not daily logs, so days without news are not proof of no restriction.

## 7. What would require real measurements (next steps)

- Ask the Korean team for their measured CNU rail data (`docs/email_to_korean_team.md`) → test the physical model and
  ML on real data.
- Ask Tashkent Metro for their rail-temperature logs or restriction logs for the elevated lines.
- Or a low-cost pilot: a thermocouple/IR sensor on one rail + logger for a few summer weeks.
- Then: re-fit G (or replace it with a deck-radiation term), retrain ML on measured targets
  (`train_and_evaluate_real_target()` in `src/train_models.py`), and build a 1–3-day-ahead warning
  from weather forecasts, which is what Hong et al. aimed for.

## 8. Section plan (from your teacher's notes)

Introduction & related work → Data & provenance (§3) → Physical model (§4) → ML & evaluation (§5) → Results →
Limitations & discussion (§6–7) → Conclusion → Abstract.
"Why the comparison is fair": all models use the same features, the same time-ordered split, and are scored only on
the test period they never saw.
