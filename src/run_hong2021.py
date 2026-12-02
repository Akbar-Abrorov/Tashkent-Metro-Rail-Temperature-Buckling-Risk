"""Runs the Hong et al. (2021) replication on the tuned Tashkent physics (v3)
and saves outputs/hong2021_*.csv.   python src/run_hong2021.py  (~15 min)"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hong2021_replication as hr  # noqa: E402

OUT = hr.ROOT / "outputs"
df = hr.load(hr.ROOT / "data/processed/rail_v3_R65_az90.csv", "rail_temp_c")
fs = {"weather + solar": hr.WEATHER_FEATURES + hr.SOLAR_FEATURES, "weather only": hr.WEATHER_FEATURES}
paper, kept = hr.run(df, "paper", repeats=5, feature_sets=fs)
paper.to_csv(OUT / "hong2021_paper_protocol_runs.csv", index=False)
timep, kept_t = hr.run(df, "time", feature_sets=fs)
timep.to_csv(OUT / "hong2021_time_split.csv", index=False)
cols = ["MAE", "RMSE", "R2", "MAE_high", "RMSE_high", "R2_high", "error_range_C", "recall_55", "precision_55"]
summary = pd.concat([paper.groupby(["features", "model"])[cols].mean().assign(protocol="paper: random 70/30 x5"),
                     timep.groupby(["features", "model"])[cols].mean().assign(protocol="chronological 80/20")]).reset_index()
summary.to_csv(OUT / "hong2021_summary.csv", index=False)
hr.empirical_baselines(df).to_csv(OUT / "hong2021_empirical_baselines.csv", index=False)
est, idx, _ = kept[("weather + solar", "XGBoost")]
X = df[hr.WEATHER_FEATURES + hr.SOLAR_FEATURES]
pd.Series(est.feature_importances_, index=X.columns).sort_values(ascending=False).to_csv(OUT / "hong2021_xgb_importance.csv")
te = df.loc[idx]
hr.importance_by_range(est, te[X.columns], te["target"]).to_csv(OUT / "hong2021_importance_by_range.csv")
print(summary.round(3).to_string())
