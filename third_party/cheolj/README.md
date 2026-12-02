# CheolJ / AML rail-temperature course (vendored)

`feature_preprocessor.py` is copied unchanged from
https://github.com/CheolJ/rail_temperature_prediction_amledu (MIT License, (c) 2020 Cheol J. Park),
the training course of Prof. Seong J. Cho's lab at Chungnam National University (authors of
Hong, Park & Cho 2021, *Sensors* 21(13):4606).

It computes the three "sun features" their course adds to the weather data:
`TSI` (total solar irradiance at the top of the atmosphere for that day),
`azimuth` and `altitude` (sun position).

Note for use in Tashkent: `el_az_changer(time, lat, lte)` defaults to Korea
(lat 36, lon 127) and expects **UTC** time (it builds Greenwich sidereal time
from the hour). `src/korean_recipe.py` calls it with Tashkent's lat/lon and
UTC timestamps and checks the result against pvlib.
