"""The batch trainer and the forecasting agent use the same calendar, lags and recursion."""

import numpy as np
import pandas as pd


def make_features(static, days, promo, holiday, start, stop, history, offset=0):
    """history includes only earlier actuals or the model's own recursive predictions."""
    n = history.shape[1]
    dates = days[start:stop]
    f = {k: np.tile(v, len(dates)).astype("float32") for k, v in static.items()}
    for k, vals in {
        "weekday": dates.dayofweek,
        "day": dates.day,
        "month": dates.month,
        "day_index": np.arange(start, stop) + offset,
    }.items():
        f[k] = np.repeat(vals, n).astype("float32")
    f["onpromotion"] = promo[start:stop].ravel()
    f["holiday"] = holiday[start:stop].ravel()
    for lag in (1, 7, 14, 28):
        f[f"lag_{lag}"] = history[start - lag : stop - lag].ravel().astype("float32")
    for width in (7, 28):
        rolling = pd.DataFrame(history[start - width : stop - 1]).rolling(width, min_periods=1).mean()
        f[f"mean_{width}"] = rolling.iloc[width - 1 :].to_numpy(dtype="float32").ravel()
    return pd.DataFrame(f, copy=False)


def recursive_predict(predict, static, days, promo, holiday, observed, horizon, offset=0):
    """The predictor only has access to observations before the cut and its own earlier forecasts."""
    origin, series_count = observed.shape
    history = np.full((origin + horizon, series_count), np.nan)
    history[:origin] = observed
    for day in range(origin, origin + horizon):
        x = make_features(static, days, promo, holiday, day, day + 1, history, offset)
        history[day] = np.maximum(0, np.expm1(predict(x)))
    return history[origin:]
