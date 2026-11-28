"""
Netflix Content Release Trend Forecasting Pipeline
====================================================
End-to-end, leakage-safe forecasting pipeline built directly on the
Netflix titles dataset. No statsmodels available in this environment
(no network access to install it), so Holt-Winters / exponential
smoothing is implemented manually with scipy.optimize, and ML models
use scikit-learn with strictly lag/calendar-based features.

Outputs a single JSON artifact consumed by the dashboard, plus printed
audit/validation logs for the engineering report.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

np.random.seed(42)
RNG_SEED = 42

# ---------------------------------------------------------------------------
# PHASE 1-2: LOAD, AUDIT, CLEAN
# ---------------------------------------------------------------------------
RAW_PATH = "./Dataset.csv"
df = pd.read_csv(RAW_PATH)

audit = {}
audit["raw_rows"] = int(len(df))
audit["raw_cols"] = list(df.columns)
audit["duplicate_show_id"] = int(df["show_id"].duplicated().sum())
audit["duplicate_full_rows"] = int(df.duplicated().sum())
audit["missing_values"] = {c: int(df[c].isna().sum()) for c in df.columns}

df["date_added_parsed"] = pd.to_datetime(df["date_added"], errors="coerce")
audit["unparseable_dates"] = int(df["date_added_parsed"].isna().sum())

# drop rows with unparseable date_added (none in this dataset, but kept for robustness)
before = len(df)
df = df.dropna(subset=["date_added_parsed"]).copy()
audit["dropped_unparseable_dates"] = int(before - len(df))

audit["date_min"] = str(df["date_added_parsed"].min().date())
audit["date_max"] = str(df["date_added_parsed"].max().date())
audit["n_movies"] = int((df["type"] == "Movie").sum())
audit["n_tvshows"] = int((df["type"] == "TV Show").sum())

# data-quality flag (documented, not removed): date_added earlier than release_year
inconsistent = df[df["date_added_parsed"].dt.year < df["release_year"]]
audit["date_added_before_release_year_count"] = int(len(inconsistent))

# ---------------------------------------------------------------------------
# FORECAST TARGET DEFINITION
# ---------------------------------------------------------------------------
# date_added = when Netflix actually added the title to its catalog. This is
# the only field that represents *release-to-platform* events over time, so
# it is the correct driver for "content release trend" forecasting.
# release_year is production year, not a platform event, and is extremely
# left-skewed/sparse for old years - unsuitable as the time axis.
audit["target_definition"] = (
    "Primary target: total number of titles added to Netflix per calendar "
    "month (derived from date_added). Secondary targets: monthly Movie "
    "adds and monthly TV Show adds, forecast independently since each has "
    "enough monthly history (both series have >60 non-trivial months)."
)

# ---------------------------------------------------------------------------
# TIME GRANULARITY DECISION
# ---------------------------------------------------------------------------
# Daily: far too sparse/noisy (many days = 0, single-digit counts elsewhere).
# Weekly: still noisy, weak seasonal signal.
# Monthly: dataset has a clear, strong monthly cadence (Netflix batches
# releases), long enough history (many years) for 12-month seasonality,
# and enough post-aggregation observations for train/val/test splits.
# Quarterly/Yearly: too few observations for reliable model comparison.
# => MONTHLY is selected.
audit["granularity_decision"] = "monthly"

# ---------------------------------------------------------------------------
# EFFECTIVE HISTORY WINDOW
# ---------------------------------------------------------------------------
# Full range 2008-01..2021-09 contains a long, extremely sparse tail
# (2008-2015: 0-20 adds/month, many single-digit/zero months - essentially
# pre-scale-up Netflix catalog activity, not representative of the
# "release trend" regime being forecast). We use the point where monthly
# volume becomes consistently non-trivial (>=30/month sustained) as the
# start of the modeled series: 2016-01. The final month, 2021-09, is
# dropped because the data was extracted mid-month (max day = 25), making
# it a PARTIAL/incomplete period, not a true observation - including it
# would corrupt trend/seasonality estimates and the final holdout.
series_start = "2016-01"
full_monthly_range = pd.period_range(
    df["date_added_parsed"].min().to_period("M"),
    df["date_added_parsed"].max().to_period("M"),
    freq="M",
)
audit["full_range_months"] = len(full_monthly_range)
audit["modeled_window_start"] = series_start
audit["last_month_excluded_as_partial"] = str(df["date_added_parsed"].max().to_period("M"))

# ---------------------------------------------------------------------------
# PHASE 3: TIME SERIES CONSTRUCTION (continuous monthly index, zero-filled)
# ---------------------------------------------------------------------------
def monthly_series(frame, mask=None):
    d = frame if mask is None else frame[mask]
    ym = d["date_added_parsed"].dt.to_period("M")
    counts = ym.value_counts()
    idx = pd.period_range(series_start, audit["last_month_excluded_as_partial"], freq="M")[:-1]  # exclude partial last month
    s = counts.reindex(idx, fill_value=0).sort_index()
    s.index = s.index.to_timestamp()
    return s

total_series = monthly_series(df)
movie_series = monthly_series(df, df["type"] == "Movie")
tv_series = monthly_series(df, df["type"] == "TV Show")

audit["n_modeled_months"] = int(len(total_series))
audit["zero_count_months_in_window"] = int((total_series == 0).sum())

print("=== AUDIT ===")
print(json.dumps(audit, indent=2, default=str))
print("\nTotal monthly series (head/tail):")
print(total_series.head())
print(total_series.tail())

# persist for next stages
total_series.to_csv("./total_monthly.csv", header=["adds"])
movie_series.to_csv("./movie_monthly.csv", header=["adds"])
tv_series.to_csv("./tv_monthly.csv", header=["adds"])
with open("./audit.json", "w") as f:
    json.dump(audit, f, indent=2, default=str)
