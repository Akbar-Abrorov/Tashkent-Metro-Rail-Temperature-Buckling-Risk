"""Builds the three explanation notebooks in notebooks/ (run, then execute with
jupyter nbconvert --execute --inplace notebooks/*.ipynb)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """import sys, json
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'tools' / 'railtemp_cnu'))
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


nb1 = nb([
    """md:# 1. Data: Tashkent weather, metro heat events, and the rail

This notebook shows the three inputs the whole project rests on:

1. **Weather** - real hourly observations from the Tashkent airport station (Meteostat / WMO 38457).
2. **What the metro reported** - dates when Tashkent Metro slowed trains on the elevated lines because the rails were too hot, and the official temperature rule.
3. **The rail itself** - the R65 rail profile used on Russian-standard (1520 mm) track.

**Where the problem is.** Only *exposed* track heats up in the sun. In Tashkent that is the elevated
**30 Years of Independence line** (the ring / Circle Line, open since 2020) and the elevated **Sergeli line**.
The underground lines are not affected.""",
    SETUP,
    """md:## 1.1 Weather data
Hourly air temperature, humidity, wind, pressure and cloud cover, June 2023 - January 2026.""",
    """w = pd.read_csv(ROOT/'data/raw/tashkent_weather_2023-06-01_2026-01-01.csv', index_col=0)
w.index = pd.to_datetime(w.index, utc=True).tz_convert('Asia/Tashkent')
print(len(w), 'hours from', w.index.min(), 'to', w.index.max())
w[['air_temp_c','rel_humidity_pct','wind_speed_ms','pressure_hpa','cloud_cover_okta']].describe().round(1)""",
    """daily = w['air_temp_c'].resample('D').max()
ax = daily.plot(figsize=(10,3.5), lw=0.8, title='Daily maximum air temperature, Tashkent')
ax.axhline(40, color='red', ls='--', lw=1); ax.set_ylabel('C'); plt.show()
print('Days with air >= 40 C per year:'); print((daily >= 40).groupby(daily.index.year).sum())""",
    """md:## 1.2 What Tashkent Metro reported
Collected from news reports quoting Tashkent Metro press releases (sources in the `source_url` column).""",
    """events = pd.read_csv(ROOT/'data/events/tashkent_metro_heat_events.csv')
events[['date','event_type','lines','speed_limit_kmh','hours','rail_temp_reported_c','air_temp_reported_c']]""",
    """md:**The official rule** (Tashkent Metro, cited in 2022 and 2023): above **+55 C** trains must slow down;
up to +60 C max 40 km/h; up to +65 C max 25 km/h; at **+70 C** trains stop.

So the number that matters for this research is **the rail temperature, especially whether it passes 55 C**.
The metro measured +65 C on 22 July 2022 and more than +55 C in mid-July 2026, when air was 40-44 C.
That is our only real-world evidence about Tashkent rail temperatures - we use it to test the model (notebook 2).""",
    """pd.read_csv(ROOT/'data/events/speed_restriction_rules.csv')""",
    """md:## 1.3 The rail: R65
The railtemp simulator only ships European rails (UIC). Tashkent's elevated metro is 1520 mm Russian-standard track
commissioned by Uzbekistan Railways, whose standard rail is **R65** (GOST R 51685-2013: 180 mm tall, 75 mm head,
150 mm foot, 82.65 cm2 of steel). `tools/railtemp_cnu/make_r65_profile.py` builds its outline.
A bigger cross-section means more steel to heat, so R65 warms up a little more slowly than UIC60.""",
    """from railtemp.utils import load_section_coordinates
uic = load_section_coordinates('UIC60'); r65 = pd.read_csv(ROOT/'data/rail_profiles/R65.csv')
fig, ax = plt.subplots(figsize=(4,5))
for df, name in [(uic,'UIC60 (Europe/Korea)'), (r65,'R65 (Tashkent)')]:
    s = df[df.Y == df.Y.iloc[0]]; ax.plot(s.X*1000, s.Z*1000, label=name)
ax.set_aspect('equal'); ax.set_xlabel('mm'); ax.set_ylabel('mm'); ax.legend(); ax.set_title('Rail cross-sections'); plt.show()""",
])

nb2 = nb([
    """md:# 2. Physical model: does the Korean model work in Tashkent? (and local tuning)

**The model.** RailTemp/CNU (github.com/aryvini/railtemp) is the heat-balance model from Hong et al. (2019), the same
Korean team as our main paper. Every hour it adds up:

- heat **in**: sunlight hitting the rail (absorptivity x sunlit area x solar radiation)
- heat **out**: wind cooling (convection) and heat radiated away
- the rail's **heat capacity** (how much steel there is), which makes rail temperature lag behind the weather

**The question** (our research question): with its published settings, does it give realistic rail temperatures in Tashkent?""",
    SETUP,
    """md:## 2.1 Test: the model as published vs what the metro reported""",
    """hot = pd.read_csv(ROOT/'outputs/hot_days_default_vs_calibrated.csv', index_col=0)
print('Highest rail temperature the PUBLISHED model ever gives (summers 2023-25):', hot.rail_max_default.max().round(1), 'C')
print('Days it puts rails above 55 C:', (hot.rail_max_default > 55).sum())
print('Days with air >= 41 C in the data:', (hot.air_max >= 41).sum())""",
    """md:**Result:** with its published settings the model *never* lets Tashkent rails pass 55 C - not even on 42-43 C days.
But the metro reported rails above 55 C on 40-44 C days (July 2026) and 65 C on 22 July 2022.
**The off-the-shelf model under-predicts by roughly 10-15 C exactly in the range that triggers speed restrictions.**
That is a real finding for the paper: the model does not transfer to Tashkent without local tuning.""",
    """md:## 2.2 Local tuning, step 1: physically plausible settings
`tools/railtemp_cnu/calibrate.py` tries 24 combinations of realistic settings (rail absorptivity 0.8-0.95,
whether the rail's underside is cooled, wind at rail level, direct vs global sunlight) over three summers.""",
    """grid = pd.read_csv(ROOT/'outputs/calibration_grid.csv')
grid[['solar_absorptivity','exclude_foot_base','wind_factor','solar_input','hot_day_rail_max_mean','hot_day_rail_max_max','summer_days_over_55']].sort_values('hot_day_rail_max_mean', ascending=False).round(1)""",
    """md:Even the hottest realistic setting falls short of the reported 55-65 C. So something the model leaves out adds heat in
Tashkent. The most likely candidates:
- the **hot concrete viaduct deck** under the rail radiating heat back (the model assumes the surroundings are at air temperature);
- **diffuse and reflected sunlight** (the model counts only the direct beam);
- the very clear, dry summer air (strong sun) - partly captured already.

## 2.3 Local tuning, step 2: one correction factor
`calibrate_gain.py` keeps the best physical settings and multiplies the solar input by one factor **G**, chosen so that on
days with air >= 41 C the rail peaks at about 60 C on average (the middle of what the metro reported).""",
    """cal = json.loads((ROOT/'outputs/calibration_tashkent.json').read_text())
print(json.dumps({k: v for k, v in cal.items() if k != 'bisection_history'}, indent=2))""",
    """md:**Next step:** notebook 4 replaces G with real physics (hot deck, diffuse light, cold sky) and gives uncertainty ranges.

**Important limitation (say this in the paper):** G is fitted to *two reported events*, not to measured rail data.
It is a lumped correction, not a physical constant. With real rail measurements it must be re-fitted - that is the
next step of the research plan.""",
    """from IPython.display import Image
Image(filename=str(ROOT/'outputs/plots/calibration_effect.png'))""",
    """ev = pd.read_csv(ROOT/'outputs/event_check.csv'); ev""",
    """md:## 2.4 What the tuned model says about Tashkent
The tuned model is run for four track directions (0 = north-south ... 135 deg), because the ring line curves through every direction.""",
    """risk = pd.read_csv(ROOT/'outputs/risk_by_summer.csv')
risk[['azimuth_deg','summer','max_rail_c','days_over_55','hours_over_55','days_over_60','days_over_65','days_over_70']].round(1)""",
    """Image(filename=str(ROOT/'outputs/plots/hot_day_profile.png'))""",
    """Image(filename=str(ROOT/'outputs/plots/restriction_hours_by_month.png'))""",
    """md:**How to read this:** hours above 55 C are hours when the metro's rule requires slowing from 60 to 40 km/h.
They cluster in June-August, between 11:00 and 18:00 with a peak at 14:00 - matching the metro's "until 18:00" rule.
Track direction changes the peak by a few degrees, so some segments of the ring will hit the limit before others.""",
])

nb3 = nb([
    """md:# 3. The Korean ML recipe on Tashkent data (Stage 1)

This reproduces the exercises from the Korean lab's course (CheolJ, handouts 2-3) that goes with Hong, Park & Cho (2021):

| Step | Course | Here |
|---|---|---|
| Models | SVM vs Random Forest | + XGBoost + a small neural network |
| Normalization | none vs StandardScaler vs MinMaxScaler | same |
| Sun features | add TSI, sun azimuth, sun altitude (their `feature_preprocessor.py`) | same code, Tashkent location |
| Split | random 70/30 | **by time, 60/20/20** (train / validation / test) |
| Scores | MAE, RMSE, R2 | + error on hot hours + how well it flags >55 C hours |

**Target (what we predict):** the rail temperature from the tuned extended-physics model **v3** (notebook 4), track east-west.
There are no measured Tashkent rail temperatures yet - when there are, the same code runs on them.

**ML words, quickly**
- *Regression*: predicting a number (rail temperature).
- *Features*: the inputs (weather, sun). *Label/target*: the answer we want to predict.
- *Train / validation / test*: learn on the first 60% of the time period, pick settings on the next 20%, and take the final "exam" on the last 20% - data the model never saw.
- *MAE*: average error in C. *RMSE*: like MAE but punishes big errors more. *R2*: share of the ups and downs the model explains (1 = perfect).""",
    SETUP + "\nimport korean_recipe as kr",
    """df = kr.load_dataset(ROOT/'data/raw/tashkent_weather_2023-06-01_2026-01-01.csv',
                     ROOT/'data/processed/rail_v3_R65_az90.csv', 'rail_temp_c')
tr, va, te = kr.chronological_split(df)
for name, part in [('train', tr), ('validation', va), ('test', te)]:
    print(f'{name:10s} {part.index.min().date()} -> {part.index.max().date()}  {len(part):6d} hours, hours > 55 C: {(part.target > 55).sum()}')""",
    """md:## 3.1 Sun features (their code) - a check first
Their `el_az_changer()` needs **UTC** time. Given Tashkent local time it is 5 hours off. We pass UTC and compare with pvlib:""",
    """print('Sun altitude, max difference vs pvlib:', (df.sun_altitude - df.solar_elevation_deg).abs().max().round(2), 'degrees')
df[['air_temp_c','sun_altitude','sun_azimuth','TSI','target']].loc['2024-07-15'].iloc[::3].round(1)""",
    """md:## 3.2 All experiments (scored on the validation period)""",
    """res = kr.run_experiments(df, eval_on='val')
res.to_csv(ROOT/'outputs/korean_recipe_validation.csv', index=False)
res[['features','model','scaling','MAE','RMSE','R2','RMSE_hot(>=45C)','recall_55','precision_55','train_seconds']].round(3)""",
    """md:### Does normalization matter? (course handout 3, section 2.7)""",
    """res[res.model.isin(['SVM','Random Forest'])].pivot_table(index=['model','features'], columns='scaling', values='RMSE').round(3)""",
    """md:Random Forest does not care about scaling (trees split on thresholds), while SVM depends on it because it measures
distances between points. Same conclusion as the course.

### Do the sun features help? (handout 3, section 2.9)""",
    """best = res.sort_values('RMSE').drop_duplicates(['features','model'])
p = best.pivot(index='model', columns='features', values='RMSE')
ax = p.plot.bar(figsize=(8,4), title='Validation RMSE (C): weather only vs weather + sun features'); ax.set_ylabel('RMSE (C)'); plt.xticks(rotation=0); plt.show(); p.round(3)""",
    """md:## 3.3 Final exam on the test period (never seen before)
We retrain the best version of each model on train + validation and score once on the test period.""",
    """from sklearn.base import clone
feats = kr.WEATHER_FEATURES + kr.SUN_FEATURES
trva = pd.concat([tr, va])
rows, preds = [], {}
for name, model in kr.make_models().items():
    data = trva.iloc[-6000:] if name == 'SVM' else trva
    _, pred, secs = kr.fit_predict(model, 'standard', data[feats], data.target, te[feats])
    preds[name] = pred
    rows.append({'model': name, **kr.metrics(te.target, pred), 'train_seconds': secs})
test = pd.DataFrame(rows); test.to_csv(ROOT/'outputs/korean_recipe_test.csv', index=False); test.round(3)""",
    """week = te.target.loc['2025-07-01':'2025-07-07']
plt.figure(figsize=(10,4)); plt.plot(week.index, week.values, 'k', lw=2, label='target (tuned physics v3)')
best_name = test.sort_values('RMSE').model.iloc[0]
plt.plot(week.index, pd.Series(preds[best_name], index=te.index).loc[week.index], '--', label=best_name)
plt.axhline(55, color='red', lw=1, ls=':'); plt.legend(); plt.ylabel('C'); plt.title('One test week'); plt.show()""",
    """md:## 3.4 Which inputs matter? (Random Forest feature importance)""",
    """from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0).fit(trva[feats], trva.target)
imp = pd.Series(rf.feature_importances_, index=feats).sort_values()
imp.plot.barh(figsize=(6,4), title='Feature importance (Random Forest)'); plt.show(); imp.sort_values(ascending=False).round(3)""",
    """md:## 3.5 What this shows - and what it does not
- The ML models learn the tuned physical model very closely from weather + sun data, and the sun features help,
  as in the Korean study.
- **This measures how well ML copies the physical model, not real-world accuracy.** The real test needs measured
  Tashkent rail temperatures (or the Korean team's measured data for a first real-data check).
- For operations, what matters is catching hours above 55 C: see `recall_55` (share of restriction hours caught) and
  `precision_55` (share of alarms that were real).""",
])

nb4 = nb([
    """md:# 4. Adding the missing physics, with uncertainty ranges (model v3)

Notebook 2 closed the gap with one correction factor (G = 1.26). That works but explains nothing.
Here we add the heat sources the Korean model leaves out, which matter on an **elevated concrete viaduct in a hot, sunny city**:

1. **Diffuse sky light** on the upper half of the rail (the original counts only the direct sun beam).
2. **The hot deck underneath.** Concrete in the sun gets much hotter than the air and radiates heat up onto the rail.
   We model its surface as air + beta x sunlight (beta = 0.02 means about 18 C hotter than air at 900 W/m2).
3. **The cold sky above.** The upper half of the rail radiates to a sky that is colder than the air (Swinbank 1963).

`src/rail_physics.py` re-implements the railtemp heat balance in numpy, about 300 times faster.
That speed lets us run hundreds of simulations, so every result comes as a range.""",
    SETUP + "\nimport rail_physics as rp",
    """md:## 4.1 Check: the fast solver reproduces railtemp exactly""",
    """df = rp.load_inputs(90)
s = rp.simulate(df, rp.Params(), t0=df.air_temp_c.iloc[0])
print('max difference vs railtemp package:', round((s - df.Tr_cnu_reference).abs().max(), 5), 'C over', len(s), 'hours')""",
    """md:## 4.2 Monte Carlo: 400 plausible settings, weighted by what the metro reported
Each uncertain setting is drawn from a realistic range (absorptivity 0.80-0.95, rail-level wind 50-100 % of
station wind, deck excess beta 0-0.035, sky view 40-60 %). Settings that put hot-day rail peaks near the reported
~60 C get more weight (a Gaussian weight, sd 3 C).""",
    """pd.read_csv(ROOT/'outputs/mc_summary.csv').round(3)""",
    """from IPython.display import Image
Image(filename=str(ROOT/'outputs/plots/mc_posterior.png'))""",
    """md:**What this shows**
- The added physics moves hot-day rail peaks from 47.8 C (published model) to about **57 C** (90 % range 54-60 C).
  That closes most of the gap with real physics, without a fudge factor.
- To reach the reported ~60 C, the settings must sit at the hot end of their ranges: a hot deck (beta ~0.026),
  high absorptivity and calm air at rail level. That tells us what to measure first.
- Nothing plausible reaches the **65 C** reported on 22 July 2022. Either that reading was a local hot spot
  ("rails and steel parts"), or something else adds heat there. That's a good discussion point for the paper.
- Days per summer above 55 C: **about 15 (90 % range 3-37)**. Model v2 gave 31-52. Both say restrictions are a
  regular summer event, but the range is wide. Real measurements would narrow it.""",
    """md:## 4.3 Model v3: the median settings""",
    """print(json.dumps(json.loads((ROOT/'outputs/physics_v3_params.json').read_text()), indent=2))""",
    """md:## 4.4 If summers get hotter
Same weighted settings, with every hour's air temperature raised by 1 or 2 C (the deck follows).""",
    """pd.read_csv(ROOT/'outputs/climate_scenarios.csv', index_col=0).filter(like='days_over_55').round(1)""",
    """Image(filename=str(ROOT/'outputs/plots/climate_scenarios.png'))""",
    """md:Each +1 C of summer warming adds roughly **6-7 restriction days per summer** (median). +2 C roughly doubles today's
number. July 2026 already set heat records in Uzbekistan, so this is not hypothetical.""",
])

nb5 = nb([
    """md:# 5. Faithful replication of Hong, Park & Cho (2021) on Tashkent data

Notebook 3 followed the lab's *course*. This one follows the *paper* step by step:

| Paper (Sensors 2021) | Here |
|---|---|
| Features: air temp, rainfall, wind, cloud, humidity + TSI, solar azimuth, altitude | same (sun features from their own code) |
| Models: XGBoost, SVM (RBF), RF, ANN (1 hidden layer, ReLU, Adam, lr 0.05, batch 100), PR2 | same |
| GridSearchCV, 5-fold | same (tuned on the first split, reused for the others) |
| Random 70/30 split, 5 repeats, averaged | same **+ a chronological split** |
| MAE / R2 / RMSE, whole range and > 40 C; error range | same + catching hours above 55 C |
| Comparison with Hunt (1.5 x air) | same + US rule (air + 17 C) |
| XGBoost feature importance | same + importance by temperature range |

Target: tuned physics v3, east-west track (no measured Tashkent data yet).""",
    SETUP,
    """s = pd.read_csv(ROOT/'outputs/hong2021_summary.csv')
s[['protocol','features','model','MAE','RMSE','R2','RMSE_high','R2_high','error_range_C','recall_55']].round(3)""",
    """md:### Paper's results vs ours (weather + solar, random split)""",
    """paper = pd.DataFrame({'model':['XGBoost','RF'], 'paper_RMSE':[0.518, None], 'paper_R2':[0.9984, None],
                      'paper_RMSE_high':[0.771, 0.927], 'paper_R2_high':[0.9415, 0.9199]})
ours = s[(s.protocol.str.startswith('paper')) & (s.features=='weather + solar') & s.model.isin(['XGBoost','RF'])][['model','RMSE','R2','RMSE_high','R2_high']]
paper.merge(ours, on='model').round(4)""",
    """md:### Do the solar features matter in the hot range? (paper: XGBoost R2 above 40 C fell from 0.94 to 0.72 without them)""",
    """s[s.model=='XGBoost'][['protocol','features','RMSE','R2_high','RMSE_high']].round(3)""",
    """md:### Random split vs chronological split
A random split scatters neighbouring hours between training and test, so with real (noisy, autocorrelated) measurements
the model has effectively "seen" the test hours and scores look better than they will be in use. The chronological split
is the honest test of predicting the future. Here both give similar scores, because our target is a smooth simulation
(the same weather always gives the same rail temperature). Expect a bigger gap once real measured data are used, and
report the chronological numbers.""",
    """s.pivot_table(index=['features','model'], columns='protocol', values='RMSE').round(3)""",
    """md:### Empirical rules (daily maximum)""",
    """pd.read_csv(ROOT/'outputs/hong2021_empirical_baselines.csv').round(3)""",
    """md:### Feature importance (XGBoost), and by temperature range""",
    """imp = pd.read_csv(ROOT/'outputs/hong2021_xgb_importance.csv', index_col=0).iloc[:,0]
print(imp.round(3)); pd.read_csv(ROOT/'outputs/hong2021_importance_by_range.csv', index_col=0).round(3)""",
    """md:**Reading this:** in the paper TSI ranked first, then azimuth, then altitude. In Tashkent, air temperature ranks first
and sun altitude second; TSI adds little, because it only changes slowly through the year (by about 3 %).
By temperature range, the sun features (altitude + azimuth) matter about twice as much at 20-40 C and above 40 C as
below 20 C. Above 40 C **wind** also becomes important: on the hottest days, wind cooling decides how far the rail
climbs above 55 C.""",
])

nb6 = nb([
    """md:# 6. Using the model: early warning, passenger impact

## 6.1 Day-ahead warning (the Korean team's TSLAM idea)
Hong et al. fed 3-hourly weather forecasts (up to 64 h ahead) into their XGBoost model to warn of speed restrictions.
We have no archive of past Tashkent forecasts, so we **simulate** forecasts: the observed weather sampled every 3 h,
plus realistic errors that grow with lead time (air temperature sd 1.0 / 1.6 / 2.0 / 2.3 C). The model is trained on
2023-24 and tested on summer 2025.""",
    SETUP,
    """ew = pd.read_csv(ROOT/'outputs/early_warning_scores.csv'); ew.round(3)""",
    """from IPython.display import Image
Image(filename=str(ROOT/'outputs/plots/early_warning.png'))""",
    """md:**How to read this.** POD is the share of restriction days that got a warning. FAR is the share of warnings that were false alarms.
Warning exactly at 55 C misses about half the restriction days, because forecasts and 3-hourly steps smooth the peak.
A **2 C safety margin (warn at 53 C)** catches about 80-87 % of restriction days, even 64 h ahead, at the cost of
about half the warnings being false alarms. A 4 C margin catches ~95 %. The metro can pick the trade-off.

## 6.2 What restrictions cost passengers (upper bound)
Ring line 21.9 km. Slowing from 60 to 40 km/h adds at most 0.5 min per km, so **up to ~11 min per end-to-end trip**.""",
    """pi = pd.read_csv(ROOT/'outputs/passenger_impact.csv'); pi""",
    """pi.groupby('azimuth_deg')[['physics_restricted_hours','restriction_days','metro_practice_restricted_hours']].mean().round(0)""",
    """md:Physically, the rail is above 55 C for only a few hours per hot day (about 25-90 hours per summer). The metro's
blanket rule ("every day until 18:00") restricts roughly **5-8 times longer** than the physics requires. A forecast-based,
hour-by-hour warning could give much of that time back. That's the practical argument for this research.
(Note: most of the ring line was closed for track work in summer 2025, so the 2025 rows are hypothetical.)""",
])

nb7 = nb([
    """md:# 7. Real-world validation and model v4 (NASA POWER satellite data)

Until now every model was checked only against a target we built ourselves. This notebook uses real-world evidence:

1. **One day of measured rail temperature** (Portugal, 9 Aug 2020, in the railtemp package). It tests the physics itself.
2. **The eight days Tashkent Metro restricted trains** (2021, 2022, 2026), with satellite sunlight and weather for those exact days
   from **NASA POWER**: CERES sunlight (direct, diffuse, global), measured sky radiation, and MERRA-2 weather.
3. **Model v4**: the extended physics, calibrated directly on those reported days, with an out-of-sample test
   (calibrate on 2022, predict 2026, and the reverse).""",
    SETUP + "\nimport rail_physics as rp",
    """md:## 7.1 Measured rail temperature (Portugal): does the published physics work on ordinary track?""",
    """import pytz
from railtemp.railtemp import CNU, Rail, RailMaterial, WeatherData
pt = pd.read_csv(ROOT/'data/raw/railtemp_example_portugal_2020-08-09.csv')  # measured day shipped with the railtemp package\npt['Date'] = pd.to_datetime(pt['Date']); pt = pt.set_index('Date')
rail = Rail(name='UIC54', azimuth=93, lat=41.482628, long=-7.183741, elev=220, cross_area=7.16e-3,
            convection_area=430.46e-3, radiation_area=430.46e-3, ambient_emissivity=0.5,
            material=RailMaterial(density=7850, solar_absort=0.8, emissivity=0.7))
w = WeatherData(solar_radiation=pt['SR'], wind_velocity=pt['Wv_avg'], ambient_temperature=pt['TA'], timezone=pytz.timezone('Europe/Lisbon'))
sim = CNU(rail=rail, weather=w); sim.run(Trail_initial=23)
res = sim.result.join(pt['RT1'])
err = res.Tr_simu - res.RT1
print(f"measured peak {res.RT1.max():.1f} C, model peak {res.Tr_simu.max():.1f} C, RMSE {np.sqrt((err**2).mean()):.2f} C, bias {err.mean():+.2f} C")
ax = res[['RT1','Tr_simu','Tamb']].rename(columns={'RT1':'measured rail','Tr_simu':'published model','Tamb':'air'}).plot(figsize=(9,3.5))
ax.set_ylabel('C'); ax.set_title('Portugal, 9 Aug 2020: measured vs modelled rail'); plt.show()""",
    """md:On ordinary ground-level track with **measured** sunlight, the published model is within about 1 C at the peak.
So the physics is sound. What fails in Tashkent is the setting (elevated concrete viaduct) and the inputs.

## 7.2 The eight reported restriction days (NASA POWER inputs)""",
    """ev = pd.read_csv(ROOT/'outputs/event_validation.csv')
ev[['date','metro_reported','air_max_c','ghi_max_wm2','A_published_worst_dir_c','B_v3_worst_dir_c','C_v3_measured_sky_worst_dir_c']]""",
    """from IPython.display import Image
Image(filename=str(ROOT/'outputs/plots/event_validation.png'))""",
    """md:The published model misses **all eight** days (never above 53 C). Model v3, tuned on other years and other data,
puts the rail above 55 C on **all six July days**. It does not for the two June days (air 36-40 C), which may have been
preventive restrictions.

## 7.3 Model v4: calibrated on the reported days
Six July days must be above 55 C, and 22 July 2022 near 65 C (sd 4 C). 600 plausible settings were tried, each weighted by
how well it matches. The June days are left out and used as a test.""",
    """cfg = json.loads((ROOT/'outputs/v4_params.json').read_text())
print(json.dumps({k: cfg[k] for k in ['posterior_90pct_ranges','event_day_max_c','effective_samples']}, indent=2))""",
    """md:### Out-of-sample test: calibrate on one year, predict the other""",
    """pd.read_csv(ROOT/'outputs/v4_crosscheck.csv')""",
    """md:Calibrated on 2022 alone, v4 predicts every 2026 restriction day (probability over 55 C: 0.95-1.00). Calibrated on 2026
alone, it predicts 2022 (0.77 and 1.00), and gives 60 C (57-64) for the 65 C report. The June days stay at about 52 C
(probability 3-9 %), which suggests those restrictions were preventive.

**What the calibration says about the physics:** the deck term is large. Its effective excess is about 0.04 K per W/m2
(range 0.024-0.049), so it carries all the heat the model is still missing. **Measuring a concrete deck's surface temperature is the most useful next measurement.**

## 7.4 Restriction days per summer, 2021-2026 (v4, hottest direction, 90 % ranges)""",
    """pd.read_csv(ROOT/'outputs/v4_risk_by_summer.csv')""",
    """Image(filename=str(ROOT/'outputs/plots/v4_risk_by_summer.png'))""",
    """pd.read_csv(ROOT/'outputs/v4_climate.csv', index_col=0).filter(like='days_over_55').round(1)""",
    """Image(filename=str(ROOT/'outputs/plots/v4_climate.png'))""",
    """md:## 7.5 Machine learning on v4 with satellite sunlight (train 2021-24, refit with 2025, test 2026)""",
    """pd.read_csv(ROOT/'outputs/ml_v4_scores.csv').drop(columns=['period']).round(3)""",
    """print(pd.read_csv(ROOT/'outputs/ml_v4_importance.csv', index_col=0).round(3).T)
pd.read_csv(ROOT/'outputs/ml_v4_real_days.csv').pivot_table(index=['features','model'], columns='day', values='predicted_max_c')""",
    """md:Adding the measured satellite sunlight roughly halves the error: RMSE 1.25-1.28 becomes 0.67-0.96 C, and R2 above 40 C
rises from 0.91 to 0.97. Every model flags all four real 2026 restriction days. With satellite data, measured global
sunlight becomes the most important input. It drives the deck term, so it explains how hot the viaduct gets.""",
])

for name, n in [("01_data_and_events.ipynb", nb1), ("02_physical_model_tuning.ipynb", nb2), ("03_korean_recipe_ml.ipynb", nb3),
                ("04_extended_physics_uncertainty.ipynb", nb4), ("05_hong2021_replication.ipynb", nb5),
                ("06_early_warning_and_impact.ipynb", nb6),
                ("07_real_world_validation_v4.ipynb", nb7)]:
    nbf.write(n, NB / name)
    print("wrote", NB / name)
