# Real data sources and people to contact

Compiled 1 Dec 2026. Ordered by how much each would help this project.
Contact details are the ones the people or organisations published themselves (papers, official pages).

## A. People and organisations in Uzbekistan (most valuable: local, same rail type, same climate)

| Who | Why | How to reach |
|---|---|---|
| **Tashkent Metro** (Toshkent metropoliteni) | They measure rail temperatures on the elevated lines (they announced readings of 55-65 °C). Ask for: rail-temperature logs, restriction dates/hours, rail type, track layout of the ring and Sergeli lines | tashmetro.uz; Telegram bot **@taklifhamdamurojaatlaruchunbot** (official channel for passenger questions and requests); Ministry of Transport hotline 71-202-22-55 (ext. 1167). An official letter from your school or teacher works best |
| **Gali-Askar R. Khalfin** (Tashkent State Transport University, TSTU) | Researches temperature stress in continuous welded rail in Uzbekistan; proposed a sensor-based monitoring system (E3S Web of Conf. 401, 02050, 2023). Co-authors: Kh. Umarov, I. Purtseladze, M. Yembergenov; also K.S. Lesov, M.M. Mirakhmedov | galiaskar1991@bk.ru (corresponding author on the paper) |
| **Ulugbek E. Ergashev** (TSTU) | 2023 PhD thesis (Russian University of Transport) on laying welded rail strings; reviews rail-temperature studies of the Tashkent and Salar track sections (S.I. Klinov) | Via TSTU, Faculty of Civil Engineering / railway track department |
| **Z.V. Kakharov** (TSTU) | 2025 monograph on continuous welded track in Uzbekistan (optimal fixing temperature +40 ± 5 °C for most regions) | ResearchGate; TSTU |
| **Mashxurbek Bobaxonov** (Asia International University) | Nov 2026 paper: thermal design envelope of CWR for Tashkent, Samarkand, Fergana, Termez, Urgench, Nukus (uses the norm "max rail = max air + 20 °C") — DOI 10.5281/zenodo.24531508 | Via the paper / university |
| **TSTU** (Tashkent State Transport University) | Largest transport university in Central Asia; could host a rooftop test rail or lend sensors | tstu.uz; +998 71 299 00 01; 1 Temiryulchilar St. |
| **Uzbekistan Railways** (O'zbekiston temir yo'llari) | Slowed intercity trains in heat (June 2022); likely log rail temperatures; commissioned the elevated metro line | railway.uz |
| **Uzhydromet** | Measured solar radiation and weather for Tashkent, incl. the event days | hydromet.uz |

## B. Researchers abroad

| Who | Why | How to reach |
|---|---|---|
| **Prof. Seong-Jin Cho**, Chungnam National University (Korea) | Measured CNU data behind Hong et al. 2019/2021 (Aug 2016 - May 2017, 10-min, 35,252 samples; and 2018-19) | scho@cnu.ac.kr (draft: `docs/email_to_korean_team.md`) |
| **Cheol-Jeong Park** (CheolJ, course author) | Course data / code | via github.com/CheolJ |
| **railtemp author** (Instituto Politécnico de Bragança, Portugal) | More measured days than the one in `railtemp/examples/data.csv` | github.com/aryvini/railtemp (issues) |
| **MxV Rail** (FAST test track, Pueblo, Colorado) | Measured rail temperatures Jan 2024 - Aug 2025 in a sunny, dry climate; solar-driven rise typically 14-19 °C above air, max ~23 °C; summer rail up to ~61 °C | mxvrail.com/our-team/contact; +1 719 584 0750 (authors S. Wilk, K. Morrison, C. Johnson) |
| **Met Office rail team** (UK) | Building a rail-temperature model (JULES) with Network Rail sensor data | alice.lake@metoffice.gov.uk (EMS2023-18 abstract) |
| **Network Rail** (UK) | Remote rail-temperature sensors rolled out since 2023 | networkrail.co.uk (research / open data requests) |

## C. Free data you can download yourself

| Data | Use | Where |
|---|---|---|
| **1 measured day of rail temperature** (Portugal, 9 Aug 2020, 5-min: rail, air, solar radiation, wind) | Real-data check of the physical model — already in the project (`railtemp/examples/data.csv`): published model peak 53.5 °C vs measured 54.7 °C | github.com/aryvini/railtemp |
| **NASA POWER** hourly solar radiation (GHI, DNI, diffuse) + weather, any point, 2001-present, free, no login | Replace our *estimated* sunlight with satellite-derived sunlight; also weather for the 2021, 2022, 2026 event days | power.larc.nasa.gov (Data Access Viewer → Hourly → Tashkent 41.27 N, 69.27 E → CSV); or `pvlib.iotools.get_nasa_power` |
| **Meteostat** hourly weather 2021-2026 | Event-day weather | `python src/fetch_weather.py --start 2021-06-01 --end 2026-11-01` |
| **Open-Meteo / ERA5** historical (incl. shortwave radiation) | Second source for sun + weather | archive-api.open-meteo.com |

## D. Useful published numbers (for the literature review)

- Russian/CIS norm: summer rail temperature ≈ air + 20 °C; on open track in sun, rails average ~20 °C above air (Soviet field studies, cited in Russian CWR literature).
- Moscow-region automatic station (10-min since 2015): measured max rail-air difference ≈ 20-21 °C on clear, calm days (preprints.ru/files/2493).
- China, monitored bridge: rail 10-15 °C above air in hot summer.
- USA (FAST, Colorado): typical +14-19 °C, max +23 °C; summer rail up to ~61 °C.
- Korea (CNU): rail max 53.0 °C in the 2016-17 dataset.
- Our Tashkent reports: > 55 °C at air 40-44 °C, i.e. at least +11-15 °C; 65 °C on 22 Jul 2022 (≈ +23-25 °C) — consistent with the hot end of these ranges.

## E. Measuring it yourself (cheapest real data)

A short rail offcut on a concrete slab on a sunny roof (never on metro property):
ESP32 + DS18B20 or K-type thermocouple + logger (≈ $20-30), every 5-10 min; plus an IR thermometer for the **concrete surface** (tests the "hot deck" idea) and, ideally, a cheap pyranometer or NASA POWER sunlight. 2-3 summer weeks are enough to test the model. Partnering with TSTU (Khalfin's group) could give access to proper sensors.
