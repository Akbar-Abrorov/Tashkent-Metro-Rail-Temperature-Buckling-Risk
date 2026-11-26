# Literature review (draft for the paper)

Written to be adapted into your own words. Each paragraph ends with the works it draws on;
full references are at the bottom. Check every reference in Zotero before submitting.

## 1. Why rail temperature matters

Continuous welded rail (CWR) has no expansion gaps, so when steel heats up the compressive stress
builds until the track can buckle. Operators protect against this with speed restrictions
on hot days. In Great Britain these heat-related restrictions and buckles cause widespread
knock-on delays, and climate change is expected to make them more frequent (Jaroszweski et al., 2019).
Network Rail now deploys remote rail-temperature sensors to replace blanket restrictions with targeted
ones (Network Rail, 2024). In Tashkent the metro applies a fixed rule: above +55 °C trains slow from 60 to
40 km/h, at +65 °C to 25 km/h, and at +70 °C they stop (Tashkent Metro press releases 2022, 2023, 2026).

## 2. Empirical models

The simplest predictors relate maximum rail temperature to maximum air temperature. Hunt (1994) proposed
rail max ≈ 1.5 × air max for British track. In the USA the industry rule is air max + about 17 °C (30 °F)
(Zhang & Al-Nazer, 2008). These rules are easy to use but ignore sun, wind and cloud. They over-predict on
cloudy days and can under-predict in strong sun (Zhang & Al-Nazer, 2008; Chapman et al., 2008).

## 3. Statistical (regression) models

Wu et al. (2010, 2012) built a multivariate regression model for Australian track, driven by Bureau of
Meteorology (BoM) forecasts 1–24 h ahead. It reached R² = 0.963 (RMSE 2.56 °C) but needs 24 inputs and
was fitted to one location and season, so it does not transfer easily (Hong et al., 2021).

## 4. Physical (heat-balance) models

Thermal models balance absorbed sunlight against convective and radiative losses. Chapman et al. (2008)
adapted a road-weather model to rails and reported a mean bias of 0.2 °C (RMSE 2.56 °C) over 200 days in
the UK. The US Federal Railroad Administration developed a heat-transfer model validated at three sites,
predicting the daily maximum within a few degrees (Zhang & Al-Nazer, 2008). Hong et al. (2019) at Chungnam
National University (CNU) added the rail's cross-section geometry and sun-shadow effect. Their model is
implemented in the open-source *railtemp* package and reached R² = 0.914 against measurements in an
independent study (railtemp thesis, IPB). The UK Met Office is now building a rail-surface temperature model on
its JULES land-surface model (Lake et al., 2023). The common weakness of physical models is that they need
local parameters (absorptivity, emissivity, surroundings) that are rarely measured (Hong et al., 2021).

## 5. Machine-learning models

Hong, Park & Cho (2021) trained XGBoost, Random Forest, SVM, an ANN and polynomial regression on 35,252
ten-minute measurements from a test rail in Daejeon, Korea. Their key idea was to add **solar features**
(total solar irradiance, solar azimuth, solar altitude) computed from time and location. With them, XGBoost
reached R² = 0.998 and RMSE 0.52 °C overall, and R² = 0.94 above 40 °C. Without them, R² above 40 °C fell to
0.72. They combined the model with weather forecasts (TSLAM) to warn of speed restrictions up to 64 h
ahead, and noted that the approach can use global forecast data for other countries.

## 6. The gap this study addresses

All of these models were developed and validated in temperate or humid climates: the UK, Korea, the USA
and Australia. None has been tested in **Central Asia**, where summers are hotter, drier and sunnier. None
has been tested on **elevated concrete viaducts**, where the deck itself heats up under the rail. No
measured rail temperatures are published for Tashkent, and the rail type and track geometry of the metro's
elevated lines are not public. This study tests whether the CNU physical model and the CNU machine-learning
recipe transfer to Tashkent. It identifies which local factors are missing and estimates how often heat
restrictions are needed.

## References

- Chapman, L., Thornes, J. E., Huang, Y., Cai, X., Sanderson, V. L., & White, S. P. (2008). Modelling of rail surface temperatures: a preliminary study. *Theoretical and Applied Climatology*, 92, 121–131. https://doi.org/10.1007/s00704-007-0313-5
- Esveld, C. (2001). *Modern Railway Track* (2nd ed.). MRT Productions.
- Hong, S., Park, C., & Cho, S. (2021). A rail-temperature-prediction model based on machine learning: warning of train-speed restrictions using weather forecasting. *Sensors*, 21(13), 4606. https://doi.org/10.3390/s21134606
- Hong, S., et al. (2019). Rail temperature prediction model (thermal analysis, CNU). *International Journal of Precision Engineering and Manufacturing-Green Technology*. https://doi.org/10.1007/s12541-019-00015-1
- Hunt, G. A. (1994). *An analysis of track buckling risk*. British Railways Research, Internal Report RRTM013.
- Jaroszweski, D., Fu, Q., & Easton, J. (2019). A data model for heat-related rail buckling: implications for operations, maintenance and long-term adaptation. *World Congress on Railway Research 2019*.
- Lake, A., Eyles, J., Susorney, H., & Skea, A. (2023). Forecasting heat-related hazards on the UK rail network. *EMS Annual Meeting 2023*, EMS2023-18.
- Network Rail (2024). Smart sensors, fewer delays: tackling heat on the tracks. networkrail.co.uk.
- Wu, Y., Rasul, M. G., Powell, J., Micenko, P., & Khan, M. (2012). Rail temperature prediction model. CQUniversity conference contribution; and Wu, Y. M. (thesis), *Development of rail temperature prediction model and software*, CQUniversity.
- Zhang, Y.-J., & Al-Nazer, L. (2008). *Development of Rail Temperature Prediction Model*. US DOT Federal Railroad Administration, Research Results RR08-06; and "Modeling rail temperature with real-time weather data", *Transportation Research Record*.
- aryvini/railtemp (software), https://github.com/aryvini/railtemp; master's thesis, Instituto Politécnico de Bragança (IPB).
- CheolJ/rail_temperature_prediction_amledu (software, MIT), https://github.com/CheolJ/rail_temperature_prediction_amledu
- Tashkent Metro press releases via gazeta.uz, kun.uz, spot.uz, daryo.uz, qalampir.uz (2021–2026); see `data/events/`.
