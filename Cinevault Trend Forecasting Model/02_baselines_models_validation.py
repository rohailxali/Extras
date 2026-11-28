"""
PHASE 4-9: EDA stats, feature engineering, baselines, candidate models,
walk-forward chronological validation, model selection.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

np.random.seed(42)

def load(name):
    s = pd.read_csv(f"./{name}_monthly.csv", index_col=0, parse_dates=True)["adds"]
    s.index.freq = "MS"
    return s

total = load("total")
movie = load("movie")
tv = load("tv")

N = len(total)
TEST_H = 6          # final holdout: last 6 months
VAL_H = 12           # walk-forward validation window: 12 one-step origins before test
TRAIN_END = N - TEST_H - VAL_H   # initial training size

assert TRAIN_END >= 24, "Insufficient history for reliable monthly seasonal modeling"

# ---------------------------------------------------------------------------
# EDA STATISTICS (used later for insights + dashboard, computed on TRAIN only
# where used for any modeling decision; full history used only for display)
# ---------------------------------------------------------------------------
def eda_stats(s):
    out = {}
    out["mean"] = float(s.mean())
    out["std"] = float(s.std())
    out["min"] = int(s.min())
    out["max"] = int(s.max())
    out["min_month"] = str(s.idxmin().date())
    out["max_month"] = str(s.idxmax().date())
    # month-of-year effect (avg by calendar month)
    moy = s.groupby(s.index.month).mean().round(1)
    out["month_of_year_avg"] = {int(k): float(v) for k, v in moy.items()}
    # rolling 3-month trend: compare last 6 months avg vs prior 6 months avg
    last6 = s.iloc[-6:].mean()
    prev6 = s.iloc[-12:-6].mean()
    out["recent_6mo_avg"] = float(last6)
    out["prior_6mo_avg"] = float(prev6)
    out["recent_trend_pct"] = float((last6 - prev6) / prev6 * 100) if prev6 > 0 else None
    # simple linear trend slope (OLS on index 0..n-1)
    x = np.arange(len(s))
    slope = np.polyfit(x, s.values, 1)[0]
    out["linear_trend_slope_per_month"] = float(slope)
    # crude seasonality strength: ratio of month-of-year variance to total variance
    resid_by_month_var = moy.var()
    out["seasonality_strength_proxy"] = float(resid_by_month_var / s.var()) if s.var() > 0 else 0.0
    # autocorrelation at lag 1 and lag 12
    def acf(series, lag):
        s1 = series[:-lag]
        s2 = series[lag:]
        if len(s1) < 2:
            return None
        return float(np.corrcoef(s1, s2)[0, 1])
    out["acf_lag1"] = acf(s.values, 1)
    out["acf_lag12"] = acf(s.values, 12) if len(s) > 12 else None
    return out

eda = {"total": eda_stats(total), "movie": eda_stats(movie), "tv": eda_stats(tv)}

# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def mae(y, yhat): return float(np.mean(np.abs(np.array(y) - np.array(yhat))))
def rmse(y, yhat): return float(np.sqrt(np.mean((np.array(y) - np.array(yhat)) ** 2)))
def smape(y, yhat):
    y, yhat = np.array(y, dtype=float), np.array(yhat, dtype=float)
    denom = (np.abs(y) + np.abs(yhat))
    denom[denom == 0] = 1.0
    return float(np.mean(2 * np.abs(y - yhat) / denom) * 100)

# ---------------------------------------------------------------------------
# BASELINE FORECASTERS  (all strictly causal: use only data up to origin t)
# ---------------------------------------------------------------------------
def naive_forecast(history):
    return history[-1]

def seasonal_naive_forecast(history):
    if len(history) >= 12:
        return history[-12]
    return history[-1]

def moving_avg_forecast(history, window=3):
    w = min(window, len(history))
    return float(np.mean(history[-w:]))

# ---------------------------------------------------------------------------
# HOLT-WINTERS (manual, additive trend + additive seasonal, period=12)
# implemented from scratch since statsmodels is unavailable offline.
# ---------------------------------------------------------------------------
def holt_winters_fit_forecast(history, period=12, seasonal=True, steps=1):
    y = np.asarray(history, dtype=float)
    n = len(y)
    use_seasonal = seasonal and n >= 2 * period

    def sse(params):
        if use_seasonal:
            alpha, beta, gamma = params
        else:
            alpha, beta = params
        alpha = np.clip(alpha, 1e-4, 0.999)
        beta = np.clip(beta, 1e-4, 0.999)
        if use_seasonal:
            gamma = np.clip(gamma, 1e-4, 0.999)
            season = list(y[:period] - np.mean(y[:period]))
            level = np.mean(y[:period])
            trend = (np.mean(y[period:2*period]) - np.mean(y[:period])) / period
        else:
            level = y[0]
            trend = y[1] - y[0] if n > 1 else 0.0
        err2 = 0.0
        for t in range(n):
            if use_seasonal:
                s_idx = t % period
                fitted = level + trend + season[s_idx]
            else:
                fitted = level + trend
            e = y[t] - fitted
            err2 += e ** 2
            last_level = level
            level = alpha * (y[t] - (season[t % period] if use_seasonal else 0)) + (1 - alpha) * (level + trend)
            trend = beta * (level - last_level) + (1 - beta) * trend
            if use_seasonal:
                season[t % period] = gamma * (y[t] - level) + (1 - gamma) * season[t % period]
        return err2

    x0 = [0.3, 0.1, 0.1] if use_seasonal else [0.3, 0.1]
    bounds = [(0.001, 0.999)] * (3 if use_seasonal else 2)
    res = minimize(sse, x0, bounds=bounds, method="L-BFGS-B")
    if use_seasonal:
        alpha, beta, gamma = np.clip(res.x, 1e-4, 0.999)
        season = list(y[:period] - np.mean(y[:period]))
        level = np.mean(y[:period])
        trend = (np.mean(y[period:2*period]) - np.mean(y[:period])) / period
    else:
        alpha, beta = np.clip(res.x, 1e-4, 0.999)
        level = y[0]
        trend = y[1] - y[0] if n > 1 else 0.0

    for t in range(n):
        if use_seasonal:
            s_idx = t % period
        last_level = level
        obs = y[t]
        deseason = obs - (season[t % period] if use_seasonal else 0)
        level = alpha * deseason + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend
        if use_seasonal:
            season[t % period] = gamma * (obs - level) + (1 - gamma) * season[t % period]

    forecasts = []
    for h in range(1, steps + 1):
        f = level + h * trend
        if use_seasonal:
            f += season[(n + h - 1) % period]
        forecasts.append(float(max(f, 0)))
    resid_std = float(np.sqrt(res.fun / n))
    return forecasts, resid_std, dict(alpha=float(alpha), beta=float(beta),
                                       gamma=float(gamma) if use_seasonal else None,
                                       seasonal=use_seasonal)

# ---------------------------------------------------------------------------
# ML FEATURE ENGINEERING (lag + calendar features; strictly causal)
# ---------------------------------------------------------------------------
def make_feature_row(hist_series_values, hist_dates, target_date):
    """hist_series_values/hist_dates: history STRICTLY BEFORE target_date."""
    y = np.asarray(hist_series_values, dtype=float)
    feat = {}
    for lag in [1, 2, 3, 6, 12]:
        feat[f"lag_{lag}"] = y[-lag] if len(y) >= lag else np.nan
    feat["roll_mean_3"] = np.mean(y[-3:]) if len(y) >= 3 else np.nan
    feat["roll_mean_6"] = np.mean(y[-6:]) if len(y) >= 6 else np.nan
    feat["roll_std_3"] = np.std(y[-3:]) if len(y) >= 3 else np.nan
    feat["month_sin"] = np.sin(2 * np.pi * target_date.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * target_date.month / 12)
    feat["trend_idx"] = len(y)  # expanding time index, causal
    return feat

FEATURE_COLS = ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
                 "roll_mean_3", "roll_mean_6", "roll_std_3",
                 "month_sin", "month_cos", "trend_idx"]

def build_ml_training_table(series, min_lag=12):
    rows, targets = [], []
    vals = series.values
    dates = series.index
    for t in range(min_lag, len(series)):
        feat = make_feature_row(vals[:t], dates[:t], dates[t])
        rows.append(feat)
        targets.append(vals[t])
    X = pd.DataFrame(rows)[FEATURE_COLS]
    y = np.array(targets)
    return X, y

def ml_forecast_one_step(series, model_ctor):
    """Trains model on all history up to end of series, forecasts next step."""
    X, y = build_ml_training_table(series)
    if len(X) < 8:
        return None
    model = model_ctor()
    model.fit(X.fillna(0), y)
    next_date = series.index[-1] + pd.offsets.MonthBegin(1)
    feat = make_feature_row(series.values, series.index, next_date)
    Xf = pd.DataFrame([feat])[FEATURE_COLS].fillna(0)
    pred = model.predict(Xf)[0]
    return float(max(pred, 0)), model

# ---------------------------------------------------------------------------
# WALK-FORWARD (ROLLING ORIGIN) VALIDATION — expanding window, h=1
# ---------------------------------------------------------------------------
def walk_forward(series, start_idx, end_idx, forecaster_name):
    """Returns (actuals, preds) for origins start_idx..end_idx-1 forecasting t+1."""
    actuals, preds = [], []
    for t in range(start_idx, end_idx):
        history = series.values[:t]
        actual = series.values[t]
        if forecaster_name == "naive":
            pred = naive_forecast(history)
        elif forecaster_name == "seasonal_naive":
            pred = seasonal_naive_forecast(history)
        elif forecaster_name == "moving_avg":
            pred = moving_avg_forecast(history, 3)
        elif forecaster_name == "holt_linear":
            fc, _, _ = holt_winters_fit_forecast(history, seasonal=False, steps=1)
            pred = fc[0]
        elif forecaster_name == "holt_winters":
            fc, _, _ = holt_winters_fit_forecast(history, seasonal=True, steps=1)
            pred = fc[0]
        elif forecaster_name == "ridge_lag":
            sub = series.iloc[:t]
            res = ml_forecast_one_step(sub, lambda: Ridge(alpha=1.0, random_state=42))
            pred = res[0] if res else naive_forecast(history)
        elif forecaster_name == "gbm_lag":
            sub = series.iloc[:t]
            res = ml_forecast_one_step(sub, lambda: GradientBoostingRegressor(
                n_estimators=80, max_depth=2, learning_rate=0.08, random_state=42))
            pred = res[0] if res else naive_forecast(history)
        else:
            raise ValueError(forecaster_name)
        actuals.append(actual)
        preds.append(pred)
    return actuals, preds

CANDIDATES = ["naive", "seasonal_naive", "moving_avg", "holt_linear", "holt_winters", "ridge_lag", "gbm_lag"]

val_start = TRAIN_END
val_end = TRAIN_END + VAL_H
test_start = val_end
test_end = N

results = {}
for name in CANDIDATES:
    va, vp = walk_forward(total, val_start, val_end, name)
    results[name] = {
        "val_mae": mae(va, vp), "val_rmse": rmse(va, vp), "val_smape": smape(va, vp),
    }

# Select best on validation sMAPE (robust to scale, target isn't near-zero)
best_name = min(results, key=lambda k: results[k]["val_smape"])

# Evaluate ALL candidates on the untouched final test window too (for the
# Model Lab comparison table), but selection itself only used validation.
for name in CANDIDATES:
    ta, tp = walk_forward(total, test_start, test_end, name)
    results[name]["test_mae"] = mae(ta, tp)
    results[name]["test_rmse"] = rmse(ta, tp)
    results[name]["test_smape"] = smape(ta, tp)
    results[name]["selected"] = (name == best_name)

print("=== VALIDATION (12 one-step origins, chronological, expanding window) ===")
for k, v in results.items():
    print(k, {kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in v.items()})
print("\nSELECTED MODEL:", best_name)

with open("./model_comparison.json", "w") as f:
    json.dump({"results": results, "selected": best_name,
               "val_window": [str(total.index[val_start].date()), str(total.index[val_end-1].date())],
               "test_window": [str(total.index[test_start].date()), str(total.index[test_end-1].date())]},
              f, indent=2)
with open("./eda.json", "w") as f:
    json.dump(eda, f, indent=2)

print("\nTrain/Val/Test sizes:", TRAIN_END, VAL_H, TEST_H, "total N=", N)
