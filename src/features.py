"""Features for a direct multi-horizon model.

Every sales feature is computed from days <= origin, so nothing in the 28-day horizon can leak.
Prices, calendar and SNAP days inside the horizon are used: a retailer knows them in advance.
"""

import warnings

import numpy as np
import pandas as pd

from src.data import Panel

HORIZON = 28
CATEGORICAL = ["item", "dept", "store", "event_name", "event_type", "event_next_day"]


def _nanmean(x, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN is intended
        return np.nanmean(x, axis=axis)


def origin_features(panel: Panel, origin: int) -> pd.DataFrame:
    """Rows ordered series-major: (series 0, h=1..28), (series 1, h=1..28), ..."""
    n = len(panel.meta)
    past = panel.sales[:, :origin]
    h = np.arange(1, HORIZON + 1)
    target = origin - 1 + h  # column index of each target day

    per_series, per_day, full = {}, {}, {}

    for name, col in [("item", "item_id"), ("dept", "dept_id"), ("store", "store_id")]:
        per_series[name] = pd.factorize(panel.meta[col], sort=True)[0]
    for w in (7, 14, 28, 56, 182, 364):
        per_series[f"roll_mean_{w}"] = _nanmean(past[:, -w:])
    last28 = np.nan_to_num(past[:, -28:])
    per_series["roll_std_28"] = last28.std(axis=1)
    per_series["zero_share_28"] = (last28 == 0).mean(axis=1)
    per_series["zero_share_182"] = _nanmean(np.where(np.isnan(past[:, -182:]), np.nan, past[:, -182:] == 0))
    recent = np.nan_to_num(past[:, -364:])[:, ::-1] > 0
    per_series["days_since_sale"] = np.where(recent.any(axis=1), recent.argmax(axis=1), 364)
    per_series["age_days"] = (~np.isnan(past)).sum(axis=1)
    per_series["ly_roll_mean_28"] = _nanmean(past[:, -364 - 28 : -364])
    group = panel.meta.groupby(["store_id", "dept_id"]).ngroup().to_numpy()
    size = np.bincount(group)
    short = np.bincount(group, np.nansum(past[:, -28:], axis=1) / 28) / size
    long = np.bincount(group, np.nansum(past[:, -364:], axis=1) / 364) / size
    per_series["dept_trend"] = (short / np.maximum(long, 1e-6))[group]

    # Same-weekday history: the latest known value sharing the target's weekday, and older ones.
    same_wd = origin - 7 + (h - 1) % 7
    wd = np.stack([past[:, same_wd - 7 * k] for k in range(26)])
    for k in range(4):
        full[f"weekday_lag_{k + 1}"] = wd[k]
    full["weekday_mean_4"] = _nanmean(wd[:4], axis=0)
    full["weekday_mean_8"] = _nanmean(wd[:8], axis=0)
    full["weekday_mean_26"] = _nanmean(wd, axis=0)
    full["ly_same_day"] = past[:, target - 364]
    full["ly_week_mean"] = _nanmean(np.stack([past[:, target - 364 + j] for j in range(-3, 4)]), axis=0)

    price = panel.price[:, target]
    usual = _nanmean(panel.price[:, origin - 364 : origin])[:, None]
    full["price"] = price
    full["price_vs_year"] = price / usual
    full["price_vs_origin"] = price / panel.price[:, [origin - 1]]
    dept_price = np.bincount(group, np.nan_to_num(usual[:, 0])) / size
    per_series["price_vs_dept"] = usual[:, 0] / dept_price[group]

    cal = panel.calendar
    per_day["h"] = h
    per_day["wday"] = cal["wday"].to_numpy()[target]
    per_day["month"] = cal["month"].to_numpy()[target]
    per_day["day_of_month"] = cal["date"].dt.day.to_numpy()[target]
    snap = {st: cal[f"snap_{st}"].to_numpy()[target] for st in panel.meta["state_id"].unique()}
    full["snap"] = np.stack([snap[st] for st in panel.meta["state_id"]])
    names = pd.factorize(cal["event_name_1"], sort=True)[0]
    per_day["event_name"] = names[target]
    per_day["event_type"] = pd.factorize(cal["event_type_1"], sort=True)[0][target]
    per_day["event_next_day"] = names[np.minimum(target + 1, len(names) - 1)]

    cols = {k: np.repeat(np.asarray(v, "float32"), HORIZON) for k, v in per_series.items()}
    cols |= {k: np.tile(np.asarray(v, "float32"), n) for k, v in per_day.items()}
    cols |= {k: np.asarray(v, "float32").ravel() for k, v in full.items()}
    return pd.DataFrame(cols, copy=False)


def training_set(panel: Panel, origin: int, n_origins: int, row_fraction: float, seed: int):
    """Stack earlier origins whose 28-day target windows all end on or before `origin`."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in range(1, n_origins + 1):
        o = origin - HORIZON * k
        y = panel.sales[:, o : o + HORIZON].ravel()
        has_history = np.repeat(~np.isnan(panel.sales[:, o - 1]), HORIZON)
        keep = ~np.isnan(y) & has_history & (rng.random(len(y)) < row_fraction)
        xs.append(origin_features(panel, o)[keep])
        ys.append(y[keep])
    return pd.concat(xs, ignore_index=True), np.concatenate(ys)
