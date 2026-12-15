import re
A="(accessed on 11 December 2026)"
R={
'wu2010':r"Wu, Y.; Munro, P.; Rasul, M.; Khan, M. A review on recent developments in rail temperature prediction for use in buckling studies. In Proceedings of the CORE 2010: Rail, Rejuvenation and Renaissance, Wellington, New Zealand, 12--15 September 2010.",
'hong2021':r"Hong, S.; Park, C.; Cho, S. A Rail-Temperature-Prediction Model Based on Machine Learning: Warning of Train-Speed Restrictions Using Weather Forecasting. {\em Sensors} {\bf 2021}, {\em 21}, 4606. \url{https://doi.org/10.3390/s21134606}.",
'zhang2008':r"Zhang, Y.-J.; Al-Nazer, L. {\em Development of Rail Temperature Prediction Model}; Report No. RR08-06; U.S. Department of Transportation, Federal Railroad Administration: Washington, DC, USA, 2008.",
'spot2022b':r"Spot.uz. Yer Usti Metro Poyezdlari Tezligi 25 km/soatgacha Tushirildi [Speed of Elevated Metro Trains Reduced to 25 km/h]. 22 July 2022. Available online: \url{https://www.spot.uz/oz/2022/07/22/metropolitan/} "+A+".",
'kun2026':r"Kun.uz. Extreme Temperatures Force Speed Restrictions on Tashkent's Elevated Metro Routes. 15 July 2026. Available online: \url{https://kun.uz/en/news/2026/07/15/extreme-temperatures-force-speed-restrictions-on-tashkents-elevated-metro-routes-6f5231} "+A+".",
'hunt1994':r"Hunt, G.A. {\em An Analysis of Track Buckling Risk}; Technical Memorandum RR-TM-013; British Railways Research: Derby, UK, 1994.",
'bobaxonov2026':r"Bobaxonov, M.M. Thermal design envelope of continuous welded rail track in the extreme continental climate of Uzbekistan. {\em Probl. Archit. Constr.} {\bf 2026}, {\em 4}, 81--88. \url{https://doi.org/10.5281/zenodo.24531508}.",
'wu2012':r"Wu, Y.; Rasul, M.G.; Powell, J.; Micenko, P.; Khan, M. Rail temperature prediction model. In Proceedings of the CORE 2012: Global Perspectives Conference on Railway Engineering, Brisbane, Australia, 2012.",
'chapman2008':r"Chapman, L.; Thornes, J.E.; Huang, Y.; Cai, X.; Sanderson, V.L.; White, S.P. Modelling of rail surface temperatures: A preliminary study. {\em Theor. Appl. Climatol.} {\bf 2008}, {\em 92}, 121--131.",
'hong2019':r"Hong, S.U.; Kim, H.U.; Lim, N.H.; Kim, K.H.; Kim, H.; Cho, S.J. A Rail-Temperature-Prediction Model Considering Meteorological Conditions and the Position of the Sun. {\em Int. J. Precis. Eng. Manuf.} {\bf 2019}, {\em 20}, 337--346. \url{https://doi.org/10.1007/s12541-019-00015-1}.",
'railtemp':r"railtemp: A Python Implementation of the CNU Rail-Temperature Model. Available online: \url{https://github.com/aryvini/railtemp} "+A+".",
'lake2023':r"Lake, A.; Eyles, J.; Susorney, H.; Skea, A. Forecasting heat-related hazards on the UK rail network. In Proceedings of the EMS Annual Meeting 2023, Bratislava, Slovakia, 4--8 September 2023; EMS2023-18.",
'kaufman2012':r"Kaufman, S.; Rosset, S.; Perlich, C.; Stitelman, O. Leakage in data mining: Formulation, detection, and avoidance. {\em ACM Trans. Knowl. Discov. Data} {\bf 2012}, {\em 6}, 15.",
'roberts2017':r"Roberts, D.R.; Bahn, V.; Ciuti, S.; Boyce, M.S.; Elith, J.; Guillera-Arroita, G.; Hauenstein, S.; Lahoz-Monfort, J.J.; Schr\"oder, B.; Thuiller, W.; et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. {\em Ecography} {\bf 2017}, {\em 40}, 913--929.",
'kapoor2023':r"Kapoor, S.; Narayanan, A. Leakage and the reproducibility crisis in machine-learning-based science. {\em Patterns} {\bf 2023}, {\em 4}, 100804.",
'networkrail2025':r"Network Rail. {\em Smart Sensors, Fewer Delays: Tackling Heat on the Tracks}; Network Rail: London, UK, 2025.",
'mxv2025':r"MxV Rail. {\em Rail Temperature Monitoring at FAST}; Technology Digest; MxV Rail: Pueblo, CO, USA, 2025.",
'khalfin2023':r"Khalfin, G.-A.; Umarov, Kh.; Purtseladze, I.; Yembergenov, M. System for determining state of continuous welded track. {\em E3S Web Conf.} {\bf 2023}, {\em 401}, 02050. \url{https://doi.org/10.1051/e3sconf/202340102050}.",
'kakharov2025':r"Kakharov, Z.V. {\em Continuous Welded Track in Uzbekistan}; Monograph; Tashkent, Uzbekistan, 2025.",
'kun2020':r"Kun.uz. First Stage of Tashkent Aerial Ring Metro Commissioned. 30 August 2020. Available online: \url{https://kun.uz/en/news/2020/08/30/first-stage-of-tashkent-aerial-ring-metro-commissioned} "+A+".",
'kun2021':r"Kun.uz. Uzbekistan Railways JSC Provides Information on Construction of 2nd Section of the Overground Metro Line. 24 December 2021. Available online: \url{https://kun.uz/en/news/2021/12/24/uzbekistan-railways-jsc-provides-information-on-construction-of-2nd-section-of-the-overground-metro-line} "+A+".",
'gost51685':r"{\em GOST R 51685-2013}; Railway Rails. General Specifications. Standartinform: Moscow, Russia, 2013.",
'meteostat':r"Meteostat. Hourly Observations, Station 38457 (Tashkent). Available online: \url{https://meteostat.net} "+A+".",
'ineichen2002':r"Ineichen, P.; Perez, R. A new airmass independent formulation for the Linke turbidity coefficient. {\em Sol. Energy} {\bf 2002}, {\em 73}, 151--157.",
'holmgren2018':r"Holmgren, W.F.; Hansen, C.W.; Mikofski, M.A. pvlib python: A python package for modeling solar energy systems. {\em J. Open Source Softw.} {\bf 2018}, {\em 3}, 884.",
'kasten1980':r"Kasten, F.; Czeplak, G. Solar and terrestrial radiation dependent on the amount and type of cloud. {\em Sol. Energy} {\bf 1980}, {\em 24}, 177--189.",
'nasapower':r"NASA Langley Research Center. POWER: Prediction of Worldwide Energy Resources, Hourly Point Data. Available online: \url{https://power.larc.nasa.gov} "+A+".",
'wielicki1996':r"Wielicki, B.A.; Barkstrom, B.R.; Harrison, E.F.; Lee, R.B.; Smith, G.L.; Cooper, J.E. Clouds and the Earth's Radiant Energy System (CERES): An Earth Observing System experiment. {\em Bull. Am. Meteorol. Soc.} {\bf 1996}, {\em 77}, 853--868.",
'gelaro2017':r"Gelaro, R.; McCarty, W.; Su\'arez, M.J.; Todling, R.; Molod, A.; Takacs, L.; Randles, C.A.; Darmenov, A.; Bosilovich, M.G.; Reichle, R.; et al. The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). {\em J. Clim.} {\bf 2017}, {\em 30}, 5419--5454.",
'kunturon2026':r"Kun.uz. Na Stantsii ``Turon'' v Tashkente Proizoshlo Chastichnoe Obrushenie Oblitsovochnykh Elementov Potolka [Partial Collapse of Ceiling Cladding at Turon Station in Tashkent]. 16 July 2026. Available online: \url{https://kun.uz/ru/news/2026/07/16/na-stansii-metro-turon-v-tashkente-proizoshlo-smeshcheniye-chasti-krovli-00bfcc} "+A+".",
'uza2026':r"UzA. Toshkent Metropolitenida Xavfsizlik Choralari Kuchaytirildi [Safety Measures Strengthened in the Tashkent Metro]. July 2026. Available online: \url{https://uza.uz/ar/posts/toshkent-metropolitenida-xavfsizlik-choralari-kuchaytirildi_883868} "+A+".",
'en1993':r"{\em EN 1993-1-2}; Eurocode 3: Design of Steel Structures---Part 1-2: General Rules---Structural Fire Design. European Committee for Standardization: Brussels, Belgium, 2005.",
'swinbank1963':r"Swinbank, W.C. Long-wave radiation from clear skies. {\em Q. J. R. Meteorol. Soc.} {\bf 1963}, {\em 89}, 339--348.",
'kish1965':r"Kish, L. {\em Survey Sampling}; Wiley: New York, NY, USA, 1965.",
'chen2016':r"Chen, T.; Guestrin, C. XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, San Francisco, CA, USA, 13--17 August 2016; pp. 785--794.",
'pedregosa2011':r"Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; et al. Scikit-learn: Machine learning in Python. {\em J. Mach. Learn. Res.} {\bf 2011}, {\em 12}, 2825--2830.",
'nguyen2027':r"Nguyen, T.-T. Risk-based characteristic neutral temperature for heat speed restrictions on continuous welded rail. {\em Reliab. Eng. Syst. Saf.} {\bf 2027}, {\em 280}, 113870. \url{https://doi.org/10.1016/j.ress.2026.113870}.",
'spot2022a':r"Spot.uz. Toshkent Metropolitenida Poyezdlar Tezligiga Vaqtincha Cheklov Joriy Etildi [Temporary Speed Restriction Introduced in the Tashkent Metro]. 20 July 2022. Available online: \url{https://www.spot.uz/oz/2022/07/20/metropolitan-tashkent/} "+A+".",
'qalampir2023':r"Qalampir.uz. Temporary Speed Restrictions Implemented in Tashkent Metro During Peak Hours. 1 June 2023. Available online: \url{https://qalampir.uz/en/news/dard-ustiga-chipk-on-tirbandlik-avzh-olgan-yer-usti-metrosida-poyezdlar-tezligi-cheklanadi-83602} "+A+".",
'kursiv2021':r"Kursiv Uzbekistan. Iz-za Zhary Ogranichena Skorost' Dvizheniya na Kol'tsevoy Linii Metro [Speed Restricted on the Ring Metro Line Due to Heat]. 2 June 2021. Available online: \url{https://uz.kursiv.media/2021-06-02/iz-za-zhary-ogranichena-skorost-dvizheniya-na-kolcevoy-linii-metro/} "+A+".",
'bosomworth2022':r"Bosomworth, C.; Spiryagin, M.; Alahakoon, S.; Cole, C.; Sneath, B.; Makin, B. Rail temperature variation under heavy haul operations. {\em Railw. Eng. Sci.} {\bf 2022}, {\em 30}, 148--161. \url{https://doi.org/10.1007/s40534-021-00268-5}.",
'zeng2018':r"Zeng, Z.; Huang, Z.; Yin, H.; Meng, X.; Wang, W.; Wang, J. Influence of track line environment on the temperature field of a double-block ballastless track slab. {\em Adv. Mech. Eng.} {\bf 2018}, {\em 10}, 1687814018812325. \url{https://doi.org/10.1177/1687814018812325}.",
'wen2021':r"Wen, W.; Li, S.; Yan, A.; Zeng, J. Numerical analysis on the time-varying temperature field distribution patterns of ballastless track steel-concrete composite box girders at ambient temperature based on field measurements. {\em Adv. Bridge Eng.} {\bf 2021}, {\em 2}, 21. \url{https://doi.org/10.1186/s43251-021-00043-w}.",
'alves2026':r"Alves, V.; Barbosa, F.; Cury, A. A cost-efficient data-driven framework for rail temperature prediction and thermal buckling risk assessment. {\em Intell. Transp. Infrastruct.} {\bf 2026}, liag016. \url{https://doi.org/10.1093/iti/liag016}.",
'ngamkhanong2022':r"Ngamkhanong, C.; Kaewunruen, S. Prediction of thermal-induced buckling failures of ballasted railway tracks using artificial neural network (ANN). {\em Int. J. Struct. Stab. Dyn.} {\bf 2022}, {\em 22}, 2250049. \url{https://doi.org/10.1142/S0219455422500493}.",
'osm':r"OpenStreetMap Contributors. OpenStreetMap Data, Extracted via the Overpass API. Available online: \url{https://www.openstreetmap.org} "+A+".",
'openmeteo':r"Open-Meteo. Previous Runs API: Archived Numerical Weather Forecasts. Available online: \url{https://open-meteo.com/en/docs/previous-runs-api} "+A+".",
'erbs1982':r"Erbs, D.G.; Klein, S.A.; Duffie, J.A. Estimation of the diffuse radiation fraction for hourly, daily and monthly-average global radiation. {\em Sol. Energy} {\bf 1982}, {\em 28}, 293--302. \url{https://doi.org/10.1016/0038-092X(82)90302-4}.",
'kunsch1989':r"K\"unsch, H.R. The jackknife and the bootstrap for general stationary observations. {\em Ann. Stat.} {\bf 1989}, {\em 17}, 1217--1241. \url{https://doi.org/10.1214/aos/1176347265}.",
'diebold1995':r"Diebold, F.X.; Mariano, R.S. Comparing predictive accuracy. {\em J. Bus. Econ. Stat.} {\bf 1995}, {\em 13}, 253--263. \url{https://doi.org/10.1080/07350015.1995.10524599}.",
'newey1987':r"Newey, W.K.; West, K.D. A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. {\em Econometrica} {\bf 1987}, {\em 55}, 703--708. \url{https://doi.org/10.2307/1913610}.",
}
s=open('body.tex').read()
keys=[]
for m in re.finditer(r'\\cite\{([^}]*)\}',s):
    for k in m.group(1).split(','):
        k=k.strip()
        if k not in keys: keys.append(k)
missing=[k for k in keys if k not in R]; assert not missing, missing
NOTREAD={'alves2026','nguyen2027','ngamkhanong2022'}
out="\\begin{thebibliography}{999}\n"+"".join(f"\\bibitem{{{k}}}"+(" % not read in full (abstract or title only)" if k in NOTREAD else "")+f"\n{R[k]}\n" for k in keys)+"\\end{thebibliography}\n"
open('refs.tex','w').write(out); print(len(keys))
