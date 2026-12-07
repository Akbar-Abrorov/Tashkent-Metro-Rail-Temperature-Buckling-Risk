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

## 4b. Extended physics with uncertainty — model v3 (Methods + Results)

The single correction factor (v2) is replaced by physics the CNU model leaves out, all relevant to an elevated
concrete viaduct in a sunny climate (`src/rail_physics.py`; notebook 04):
diffuse sky light on the upper rail; radiation exchange with a **cold sky** above (Swinbank) and a **hot concrete deck**
below (deck surface = air + β·GHI). The fast numpy solver reproduces the railtemp package to 0.0002 °C, about 300× faster.

- **Monte Carlo:** 400 samples over plausible ranges (absorptivity 0.80–0.95, rail-level wind 50–100 % of station
  wind, β 0–0.035 K per W/m², sky view 40–60 %), weighted by agreement with the metro's reports (Gaussian, sd 3 °C).
  (`outputs/mc_summary.csv`)
- Hot-day (air ≥ 41 °C) mean rail max: **56.8 °C (90 % range 53.9–59.5)**, versus 47.8 °C for the published model.
  So **physics closes most of the gap without a fudge factor**. Reaching ~60 °C needs the hot end of the ranges:
  hot deck (β ≈ 0.026), high absorptivity, calm air at rail level.
- No plausible setting reaches **65 °C** (reported 22 Jul 2022). This is a discussion point: a local hot spot (the report says
  "rails and steel parts") or an unmodelled heat source.
- Days per summer above 55 °C: **≈15 (90 % range 3–37)**; above 60 °C: ≈0.3 (0–4); above 65 °C: none.
- **Climate scenarios** (`outputs/climate_scenarios.csv`): +1 °C summer air → 19 days (5–44); +2 °C → 26 days (11–57).
  Each +1 °C adds about 6–7 restriction days per summer.

## 5. Machine learning (Methods + Results)

### 5.1 The lab's course recipe (notebook 03; CheolJ handouts 2–3), target = v3

Validation RMSE (°C), best scaling (`outputs/korean_recipe_validation.csv`):

| Model | Weather only | Weather + sun |
|---|---|---|
| SVM | 4.91 | 1.25 |
| Random Forest | 4.86 | 1.26 |
| XGBoost | 4.70 | 1.07 |
| Neural net (MLP) | 4.60 | 1.16 |

Sun features cut the error by ~75 %. Scaling does not matter for RF, but it does for SVM (4.87 → 1.31 °C with sun features).
Final test (2025-06-26 → 2026-01-01): MLP RMSE 0.79, XGBoost 0.81, RF 0.94, SVM 0.98 °C. Hours > 55 °C caught: MLP 97 %, RF 80 %, XGBoost 77 %.

### 5.2 Faithful replication of Hong et al. (2021) (notebook 05; `outputs/hong2021_summary.csv`)

Same features (incl. rainfall), same five models (XGBoost, SVM, RF, ANN, PR2), GridSearchCV 5-fold,
random 70/30 × 5 repeats, plus a chronological 80/20 split.

| | Paper (Korea, measured) | Tashkent (v3, random split) | Tashkent (chronological) |
|---|---|---|---|
| XGBoost RMSE, all | 0.518 °C | 0.888 °C | 0.834 °C |
| XGBoost R², all | 0.9984 | 0.996 | 0.997 |
| XGBoost RMSE > 40 °C | 0.771 °C | 0.833 °C | 0.936 °C |
| XGBoost R² > 40 °C | 0.9415 | 0.960 | 0.952 |
| RF R² > 40 °C | 0.9199 | 0.924 | 0.939 |
| XGBoost R² > 40 °C **without** solar features | 0.7243 | −0.98 | −0.79 |

- Same ranking as the paper: XGBoost best overall; PR2 worst (RMSE ≈ 1.6–1.7 °C).
- Solar features are even **more** essential in Tashkent than in Korea: without them the hot-range R² goes negative,
  i.e. weather alone cannot tell how hot the rail gets above 40 °C.
- Random vs chronological split give similar scores here because the target is a smooth simulation. With measured
  data, report the chronological numbers.
- Empirical rules on daily maxima (`outputs/hong2021_empirical_baselines.csv`): Hunt (1.5 × air) RMSE 7.1 °C,
  US rule (air + 17 °C) RMSE 5.3 °C, versus ~0.9 °C for the ML models (hourly).
- Feature importance (XGBoost): air temperature 0.72, sun altitude 0.21, cloud 0.03, sun azimuth 0.03, TSI 0.004.
  The paper ranked TSI first; here TSI varies only ~3 % over the year. By range (permutation importance), sun features matter
  about twice as much at 20–40 °C and > 40 °C as below 20 °C, and **wind** grows in importance above 40 °C.

### 5.3 Early warning, TSLAM-style (notebook 06; `outputs/early_warning_scores.csv`)

XGBoost (trained 2023–24) driven by **simulated** 3-hourly forecasts with lead-time-growing errors, scored on
summer 2025 (23 restriction days in the v3 truth):

| Lead | Warn at 55 °C: POD / FAR | Warn at 53 °C: POD / FAR | Warn at 51 °C: POD / FAR |
|---|---|---|---|
| nowcast | 0.57 / 0.13 | 0.87 / 0.41 | 0.97 / 0.65 |
| 24 h | 0.50 / 0.22 | 0.82 / 0.47 | 0.94 / 0.65 |
| 64 h | 0.53 / 0.35 | 0.81 / 0.54 | 0.95 / 0.67 |

A 2 °C safety margin catches ~80–87 % of restriction days up to 64 h ahead, with about half of warnings false alarms.

### 5.4 Passenger impact (`outputs/passenger_impact.csv`)

Ring line 21.9 km: 60 → 40 km/h adds at most 0.5 min/km, so **up to ~11 min per end-to-end trip**. The rail is above
55 °C for about 25–90 h per summer, but the metro's blanket rule (every restricted day until 18:00) covers 156–429 h,
**5–8× longer than the physics requires**. Hour-by-hour warnings could recover much of that time.


## 5b. Real-world validation and model v4 (notebook 07) — the strongest result so far

**Data.** NASA POWER hourly, 2021-01 to 2026-11 (sunlight to 2026-08-31): CERES global, direct and diffuse sunlight,
downward sky longwave, cloud amount; MERRA-2 air temperature, wind (10 m, 2 m), humidity, rain, pressure. Checked
against the airport station 2023-25: summer daily-max air temperature differs by 0.2 C on average (r = 0.95).

**Measured day (Portugal, 9 Aug 2020, railtemp example data).** Published model: peak 53.5 C against 54.7 C measured;
RMSE 2.7 C, bias -2.2 C. The physics works on ordinary ground-level track with measured sun.

**The eight reported restriction days** (`outputs/event_validation.csv`; daily rail max, hottest direction):

| Day | Air max | Reported | Published | v3 |
| --- | --- | --- | --- | --- |
| 2021-06-02 | 36.4 C | restriction | 42.0 | 52.2 |
| 2022-06-27 | 39.6 C | restriction | 44.5 | 52.4 |
| 2022-07-20 | 41.8 C | 40 km/h | 48.7 | 57.3 |
| 2022-07-22 | 43.6 C | rail 65 C | 52.2 | 61.7 |
| 2026-07-15 | 41.4 C | rail > 55 C | 48.9 | 58.2 |
| 2026-07-16 | 43.0 C | restriction | 50.8 | 60.3 |
| 2026-07-17 | 44.2 C | restriction | 50.8 | 59.0 |
| 2026-07-19 | 46.2 C | restriction | 53.3 | 63.0 |

The published model misses all eight days; v3 (tuned on other years) is above 55 C on all six July days.

**Model v4** (`outputs/v4_params.json`): extended physics with measured sky radiation, calibrated on the six July days
(> 55 C, logistic weight) and 65 C on 22 Jul 2022 (sd 4 C); 600 Monte Carlo samples, effective sample size 167.
Settings: absorptivity 0.90 (0.81-0.94), rail-level wind 0.64 x 10 m wind (0.51-0.90), deck excess beta 0.041 K per W/m2
(0.024-0.049), sky view 0.47.

**Out-of-sample test** (`outputs/v4_crosscheck.csv`): calibrated on 2022 only, v4 gives P(> 55 C) = 0.95-1.00 for all four
2026 days. Calibrated on 2026 only: 0.77 and 1.00 for the 2022 days, and 60.1 C (57.3-63.5) for the reported 65 C.
June days: 52-53 C, P = 0.03-0.09, so those restrictions were probably preventive.

**Restriction days** (`outputs/v4_risk_by_summer.csv`, median and 90 % range, hottest direction; 2026 = May-Aug only):
2021 15 (5-32), 2022 14 (6-26), 2023 16 (5-24), 2024 10 (3-20), 2025 20 (8-38), 2026 26 (10-43).
Average 17 (6-31); +1 C: 23 (9-39); +2 C: 32 (14-51), about +7 days per degree. Days above 60 C: about 1-3 per summer;
above 65 C: almost none.

**ML with satellite sun** (`outputs/ml_v4_scores.csv`; train 2021-25, test 2026, target v4 hottest direction):

| Features | Model | RMSE | R2 > 40 C | Recall / precision > 55 C |
| --- | --- | --- | --- | --- |
| Hong 2021 | XGBoost | 1.28 C | 0.906 | 0.88 / 0.84 |
| Hong 2021 | MLP | 1.25 C | 0.921 | 0.90 / 0.89 |
| + satellite sun | XGBoost | 0.72 C | 0.970 | 0.88 / 0.90 |
| + satellite sun | MLP | 0.67 C | 0.977 | 0.92 / 0.91 |

All models flag the four real 2026 restriction days. With satellite sun, measured GHI is the top feature (importance 0.81):
it drives the deck term.

**Limitations to add:** the deck term carries all remaining missing heat (beta near the top of its range), so it is an
effective value. MERRA-2 air temperature is a grid average, up to ~2 C off the station on extreme days. Only eight
reported days are available, and no "no-restriction" days are confirmed.

## 6. Limitations (say these plainly)

1. **No measured Tashkent rail temperatures.** The tuning uses two reported events (one with an approximate air
   temperature). In v2, G = 1.26 is a lumped correction, not a physical constant. v3 uses physics, but its deck and wind
   settings are still inferred from those reports, not measured.
1b. Forecast errors in the early-warning test are simulated, not real archived forecasts.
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
- Then: re-weight the v3 Monte Carlo against the measurements (or fit β, absorptivity and wind directly), retrain ML on measured targets
  (`train_and_evaluate_real_target()` in `src/train_models.py`), and build a 1–3-day-ahead warning
  from weather forecasts, which is what Hong et al. aimed for.

## 8. Section plan (from your teacher's notes)

Introduction & related work → Data & provenance (§3) → Physical model (§4) → ML & evaluation (§5) → Results →
Limitations & discussion (§6–7) → Conclusion → Abstract.
"Why the comparison is fair": all models use the same features, the same time-ordered split, and are scored only on
the test period they never saw.
