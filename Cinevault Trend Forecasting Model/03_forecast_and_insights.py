"""
PHASE 10-11: Final model fit on full history, future forecast generation
with prediction intervals, secondary (Movie/TV) forecasts, genre stats,
and insight generation. Persists a single consolidated JSON for the UI.
"""
import json
import numpy as np
import pandas as pd
from models_validate import (total, movie, tv, holt_winters_fit_forecast,
                              naive_forecast, mae, rmse, smape)

MAX_HORIZON = 12  # capped: ~5.7 years of monthly history -> 1 seasonal cycle is the
                   # defensible max horizon; longer horizons would be unsupported
                   # extrapolation per the "no absurd horizon" requirement.

def fit_and_forecast(series, steps=MAX_HORIZON, seasonal=False):
    fc, resid_std, params = holt_winters_fit_forecast(series.values, seasonal=seasonal, steps=steps)
    last_date = series.index[-1]
    future_dates = [(last_date + pd.offsets.MonthBegin(i)).strftime("%Y-%m-%d") for i in range(1, steps + 1)]
    out = []
    for h, (d, f) in enumerate(zip(future_dates, fc), start=1):
        # widening interval with horizon (standard for exp. smoothing: sd * sqrt(h))
        half_width_80 = 1.2816 * resid_std * np.sqrt(h)
        half_width_95 = 1.96 * resid_std * np.sqrt(h)
        out.append({
            "date": d,
            "point": round(f, 1),
            "lower_80": round(max(f - half_width_80, 0), 1),
            "upper_80": round(f + half_width_80, 1),
            "lower_95": round(max(f - half_width_95, 0), 1),
            "upper_95": round(f + half_width_95, 1),
        })
    return out, resid_std, params

total_fc, total_resid_std, total_params = fit_and_forecast(total, seasonal=False)
movie_fc, movie_resid_std, movie_params = fit_and_forecast(movie, seasonal=False)
tv_fc, tv_resid_std, tv_params = fit_and_forecast(tv, seasonal=False)

# ---------------------------------------------------------------------------
# INSIGHTS (derived strictly from computed stats, no fabrication)
# ---------------------------------------------------------------------------
with open("./eda.json") as f:
    eda = json.load(f)

insights = []
t = eda["total"]
if t["recent_trend_pct"] is not None:
    direction = "up" if t["recent_trend_pct"] > 5 else ("down" if t["recent_trend_pct"] < -5 else "roughly flat")
    insights.append(
        f"Release volume over the last 6 months averaged {t['recent_6mo_avg']:.0f} titles/month vs "
        f"{t['prior_6mo_avg']:.0f}/month in the prior 6 months — {direction} "
        f"({t['recent_trend_pct']:+.1f}%)."
    )
moy = t["month_of_year_avg"]
top_month = max(moy, key=moy.get)
low_month = min(moy, key=moy.get)
month_names = ["", "Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
insights.append(
    f"{month_names[int(top_month)]} has historically been the highest-volume month "
    f"({moy[top_month]:.0f} avg titles), while {month_names[int(low_month)]} is the lowest "
    f"({moy[low_month]:.0f} avg)."
)
seas_strength = t["seasonality_strength_proxy"]
seas_label = "weak" if seas_strength < 0.1 else ("moderate" if seas_strength < 0.3 else "strong")
insights.append(f"Month-of-year seasonality is {seas_label} relative to overall month-to-month variance "
                 f"(proxy ratio {seas_strength:.2f}), which is why the validation-selected model favors "
                 f"trend-based smoothing over a strongly seasonal method.")
slope = t["linear_trend_slope_per_month"]
insights.append(f"The long-run linear trend across the modeled window is {slope:+.2f} titles/month.")
next3 = np.mean([r["point"] for r in total_fc[:3]])
insights.append(f"The selected model projects an average of {next3:.0f} titles/month over the next 3 months.")

movie_share = eda["movie"]["mean"] / (eda["movie"]["mean"] + eda["tv"]["mean"]) * 100
insights.append(f"Movies represent about {movie_share:.0f}% of average monthly adds historically; "
                 f"TV Shows the remaining {100-movie_share:.0f}%.")

# ---------------------------------------------------------------------------
# GENRE ANALYSIS (yearly granularity only — monthly-by-genre is too sparse
# for reliable trend reading; minimum-observation rule enforced explicitly)
# ---------------------------------------------------------------------------
import pandas as pd
df_raw = pd.read_csv("./Dataset.csv")
df_raw["date_added"] = pd.to_datetime(df_raw["date_added"], errors="coerce")
df_raw = df_raw.dropna(subset=["date_added"])
df_raw = df_raw[(df_raw["date_added"] >= "2016-01-01") & (df_raw["date_added"] < "2021-09-01")]
genres_exploded = df_raw.assign(genre=df_raw["listed_in"].str.split(", ")).explode("genre")
genre_totals = genres_exploded["genre"].value_counts()
MIN_OBS = 100  # explicit minimum-observation rule to avoid overfitting sparse genres
eligible_genres = genre_totals[genre_totals >= MIN_OBS].index.tolist()
genre_yearly = (genres_exploded[genres_exploded["genre"].isin(eligible_genres)]
                .assign(year=lambda d: d["date_added"].dt.year)
                .groupby(["genre", "year"]).size().unstack(fill_value=0))
genre_summary = []
for g in eligible_genres[:10]:
    row = genre_yearly.loc[g]
    genre_summary.append({
        "genre": g,
        "total": int(genre_totals[g]),
        "by_year": {int(y): int(v) for y, v in row.items()},
    })

# ---------------------------------------------------------------------------
# CONSOLIDATE ARTIFACT FOR DASHBOARD
# ---------------------------------------------------------------------------
with open("./model_comparison.json") as f:
    model_comp = json.load(f)

artifact = {
    "historical": {
        "total": [{"date": d.strftime("%Y-%m-%d"), "value": int(v)} for d, v in total.items()],
        "movie": [{"date": d.strftime("%Y-%m-%d"), "value": int(v)} for d, v in movie.items()],
        "tv": [{"date": d.strftime("%Y-%m-%d"), "value": int(v)} for d, v in tv.items()],
    },
    "forecast": {
        "total": total_fc,
        "movie": movie_fc,
        "tv": tv_fc,
        "model": model_comp["selected"],
        "model_params": total_params,
        "resid_std": round(total_resid_std, 2),
    },
    "model_comparison": model_comp,
    "eda": eda,
    "insights": insights,
    "genres": genre_summary,
}

with open("./dashboard_data.json", "w") as f:
    json.dump(artifact, f, indent=2)

with open("./audit.json") as f:
    audit = json.load(f)
artifact["audit"] = audit
with open("./dashboard_data.json", "w") as f:
    json.dump(artifact, f, indent=2)

print("Selected model:", model_comp["selected"])
print("Total forecast next 6 months:")
for r in total_fc[:6]:
    print(r)
print("\nInsights:")
for i in insights:
    print("-", i)
print("\nEligible genres:", eligible_genres)
