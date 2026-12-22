"""Forecasting models. Each returns an array (n_series, 28) using only days <= origin."""

import warnings

import lightgbm as lgb
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.data import Panel
from src.features import CATEGORICAL, HORIZON, training_set


def seasonal_naive(panel: Panel, origin: int) -> np.ndarray:
    """Repeat the last observed week."""
    week = np.nan_to_num(panel.sales[:, origin - 7 : origin])
    return np.tile(week, (1, HORIZON // 7))


def moving_average(panel: Panel, origin: int, window: int = 28) -> np.ndarray:
    """Flat forecast at the mean of the last 28 days."""
    recent = panel.sales[:, origin - window : origin]
    n = np.maximum((~np.isnan(recent)).sum(axis=1), 1)
    return np.repeat((np.nansum(recent, axis=1) / n)[:, None], HORIZON, axis=1)


def ets_top_down(panel: Panel, origin: int, history: int = 728) -> np.ndarray:
    """Holt-Winters per store-department, split to items by their share of the last 28 days."""
    group = panel.meta.groupby(["store_id", "dept_id"]).ngroup().to_numpy()
    recent = np.nansum(panel.sales[:, origin - 28 : origin], axis=1)
    christmas = panel.calendar["event_name_1"].to_numpy()[origin - history : origin] == "Christmas"
    out = np.zeros((len(panel.meta), HORIZON), dtype="float32")
    for g in np.unique(group):
        rows = group == g
        y = np.nansum(panel.sales[rows, origin - history : origin], axis=0).astype(float)
        for t in np.flatnonzero(christmas):  # stores closed: replace with the same weekday a week earlier
            y[t] = y[t - 7] if t >= 7 else y[t + 7]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                       seasonal_periods=7).fit()
        total = np.maximum(fit.forecast(HORIZON), 0)
        share = recent[rows] / max(recent[rows].sum(), 1)
        out[rows] = share[:, None] * total
    return out


def lgbm_dataset(panel: Panel, origin: int, cfg: dict) -> lgb.Dataset:
    x, y = training_set(panel, origin, cfg["n_train_origins"], cfg["row_fraction"], cfg["seed"])
    data = lgb.Dataset(x, y, categorical_feature=CATEGORICAL, params={"max_bin": cfg["params"]["max_bin"]})
    return data.construct()  # raw frame is released once binned


def train_lgbm(data: lgb.Dataset, cfg: dict, rounds: int, **objective) -> lgb.Booster:
    params = {"verbose": -1, "seed": cfg["seed"], "num_threads": cfg["num_threads"],
              **cfg["params"], **objective}
    return lgb.train(params, data, num_boost_round=rounds)


def predict_lgbm(model: lgb.Booster, x, num_iteration=None) -> np.ndarray:
    pred = model.predict(x, num_iteration=num_iteration).reshape(-1, HORIZON)
    return np.maximum(pred, 0).astype("float32")


def conformal_offsets(actual, lower, upper, groups, alpha: float) -> np.ndarray:
    """CQR: per-group amount to widen (or shrink) [lower, upper], learned on a past window."""
    score = np.maximum(lower - actual, actual - upper)
    offsets = np.zeros(len(actual))
    for g in np.unique(groups):
        s = score[groups == g]
        s = s[~np.isnan(s)]
        q = min(1.0, np.ceil((len(s) + 1) * (1 - alpha)) / len(s))
        offsets[groups == g] = np.quantile(s, q, method="higher")
    return offsets


def volume_groups(panel: Panel, origin: int) -> np.ndarray:
    """Five bands by mean daily sales in the 28 days before the origin."""
    mean = np.nansum(panel.sales[:, origin - 28 : origin], axis=1) / 28
    return np.digitize(mean, [0.25, 0.75, 1.5, 4.0])


