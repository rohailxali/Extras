# CineVault Trend Forecasting Model

A statistically-grounded, leakage-free forecasting pipeline built directly on the supplied Netflix titles dataset, plus an interactive analytics dashboard.

**Open `index.html` in any browser** — it's fully self-contained (data is embedded, charts render via Chart.js from a CDN).

## What's in this folder

| File | Purpose |
|---|---|
| `index.html` | The dashboard — Overview, Trends, Forecast, Model Lab, Explorer, Methodology |
| `01_pipeline_audit_and_timeseries.py` | Data audit, target/granularity decisions, continuous monthly time-series construction |
| `02_baselines_models_validation.py` | Feature engineering, baselines, candidate models, walk-forward validation |
| `03_forecast_and_insights.py` | Final model refit, future forecast + intervals, insight/genre generation |
| `dashboard_data.json` | The exact computed output consumed by the dashboard (nothing in the UI is fabricated) |

Run order: `01 → 02 → 03` (each writes intermediate artifacts the next stage reads). Requires `pandas`, `numpy`, `scipy`, `scikit-learn`.

## Dataset

8,790 Netflix titles, 10 columns (`show_id, type, title, director, country, date_added, release_year, rating, duration, listed_in`). No missing values, no duplicate IDs, no unparseable dates. `date_added` spans 2008-01-01 to 2021-09-25 (partial month).

## Forecast target & why

`date_added` is the only field that represents an actual platform event over time — when a title was added to Netflix's catalog. `release_year` is production year and is a poor proxy for "release trend" (extremely long-tailed back to 1925, and doesn't reflect Netflix's own release cadence). So:

- **Primary target:** total titles added to Netflix per month
- **Secondary targets:** Movies-added/month and TV-Shows-added/month, forecast independently

## Time granularity

**Monthly.** Daily/weekly is too sparse and noisy for this catalog; quarterly/yearly leaves too few points to validate reliably. Monthly aggregation preserves seasonal structure while giving ~68 usable observations.

## Effective modeled window: 2016-01 → 2021-08 (68 months)

- 2008–2015 excluded: sub-scale activity (often 0–20 adds/month) not representative of the trend regime being forecast.
- 2021-09 excluded: the dataset was extracted mid-month (last date is the 25th) — a **partial period**, not a true zero or full observation.
- The monthly index is continuous and explicitly zero-filled where applicable — no periods are silently dropped.

## Feature engineering (leakage-safe)

Lags 1/2/3/6/12, rolling mean/std, sine/cosine month encoding, expanding time index — every feature for a given month is computed **only** from data strictly before that month. Verified via code inspection: `make_feature_row()` only ever slices history `< target_date`.

## Validation strategy

Strictly chronological, no shuffling, no random splits:

1. **Training:** first 50 months
2. **Validation:** 12 expanding-window, one-step-ahead walk-forward origins (model *selection* happens here only)
3. **Test (final holdout):** last 6 months — evaluated for transparency, never used to pick a model

## Baselines

Naive (last value), Seasonal Naive (value 12 months prior), 3-month trailing Moving Average.

## Candidate models

- Holt's Linear Trend (implemented from scratch — see note below)
- Additive Holt-Winters, period 12 (implemented from scratch)
- Ridge Regression on lag/calendar features
- Gradient Boosting Regressor on lag/calendar features

**Note on statsmodels:** this sandbox has no network access, so `statsmodels` couldn't be installed. Exponential smoothing (Holt / Holt-Winters) was implemented directly with NumPy/SciPy, fitting smoothing parameters by minimizing in-sample sum-of-squared one-step errors via L-BFGS-B — the same objective `statsmodels.ExponentialSmoothing` uses internally.

## Evaluation metrics

MAE, RMSE, and sMAPE (chosen over MAPE because the target can be small and MAPE blows up near zero; sMAPE is bounded and scale-robust).

## Selected model

**Holt's Linear Trend**, chosen by lowest validation sMAPE (12.84%). Seasonal Holt-Winters did *not* win — month-of-year seasonality in this window is weak (seasonality-strength proxy ≈ 0.09), so the extra seasonal parameters added noise rather than signal. Ridge/GBM lag models underperformed the simpler smoothing methods — 68 monthly observations is thin for models with 11 engineered features.

The selected model is refit on the **entire** 68-month history before generating the live forecast.

## Forecast horizon

Capped at **12 months** (3/6/12 selectable in the UI). With ~5.7 years of history, forecasting materially beyond one seasonal cycle would be unsupported extrapolation — the UI deliberately does not offer 24 months.

## Uncertainty

Prediction intervals widen with horizon (half-width ∝ residual-σ × √h), the standard approach for exponential-smoothing-family forecasts. Both 80% and 95% bands are shown and explicitly labeled as calibrated ranges, not guarantees.

## Key findings (from the actual data)

- Recent 6-month average: ~179 titles/month vs. ~150/month the prior 6 months (**+19.5%**)
- December is the highest-volume month historically (~156 avg); February the lowest (~92 avg)
- Long-run linear trend: **+2.25 titles/month**
- Movies ≈ 70% of monthly adds, TV Shows ≈ 30%
- Model comparison and forecast tables in the dashboard are pulled directly from `dashboard_data.json` — no numbers were hand-typed into the UI

## Genre analysis

Yearly granularity only (monthly-by-genre is too sparse), restricted to genres with **≥100 observations** in the modeled window — an explicit minimum-observation rule to avoid overfitting or forecasting noise from small categories. No genre-level forecasts are generated, only historical volume.

## Architecture note / scope

This deliverable is a rigorous **analysis + dashboard**, not a deployed Next.js/FastAPI production stack — the sandbox this was built in has no outbound network access, so `npm install`, a live dev server, and cloud deployment aren't possible here. The dashboard has been updated to be a self-contained static site with an `index.html` file that dynamically fetches the precomputed data via `fetch()`, making it ready for immediate Vercel deployment without requiring a build step or a host. It reproduces the UX goals (tabs, interactive forecast horizon/series selectors, responsive layout, reduced-motion support) without requiring a build step or a host. The three Python scripts are ordinary, framework-free pandas/sklearn/scipy code and can be dropped into a real API service (FastAPI/Flask) behind a Next.js frontend with minimal changes if you want to take it further.

## Genuine limitations

- 68 monthly observations is a small sample for time-series ML; tree/linear lag models are visibly weaker than simple smoothing here — documented, not hidden.
- Test-window error (2021-03 → 2021-08, a volatile reopening period) is materially higher than validation error for every candidate. This is disclosed on the Model Lab page rather than papered over.
- Prediction intervals assume roughly Gaussian, homoscedastic one-step residuals — a simplification standard for this model family but worth knowing about.
- No deep learning was used — 68 observations doesn't come close to justifying it.
