"""Forecast accuracy metrics at item-store, store and total level."""

import numpy as np
import pandas as pd


def naive_scale(history: np.ndarray) -> np.ndarray:
    """Mean squared day-over-day change per row, counted from each row's first non-zero sale."""
    h = np.nan_to_num(history)
    started = np.cumsum(h, axis=1) > 0
    diff2 = np.diff(h, axis=1) ** 2
    valid = started[:, :-1]
    n = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (diff2 * valid).sum(axis=1) / n, np.nan)


def rmsse(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-row RMSSE. NaN where the scale is undefined or zero (no usable history)."""
    mse = np.nanmean((actual - forecast) ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(scale > 0, np.sqrt(mse / scale), np.nan)


def aggregate(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Sum rows by group label (sorted order), treating NaN as zero sales."""
    x = np.nan_to_num(x)
    return np.stack([x[groups == g].sum(axis=0) for g in np.unique(groups)])


def evaluate(actual, forecast, history, revenue, stores) -> pd.DataFrame:
    """Tidy metrics (level, metric, value) for one model and one fold.

    revenue: dollar sales per series over the 28 days before the origin, used as WRMSSE weights.
    """
    ones = np.zeros(len(actual), dtype=int)
    rows = []
    for level, groups in [("item", None), ("store", stores), ("total", ones)]:
        if groups is None:
            keep = ~np.isnan(actual).all(axis=1)
            a, f, h, w = actual[keep], forecast[keep], history[keep], revenue[keep]
        else:
            a, f, h = (aggregate(x, groups) for x in (actual, forecast, history))
            w = aggregate(revenue[:, None], groups)[:, 0]
        r = rmsse(a, f, naive_scale(h))
        ok = ~np.isnan(r)
        rows += [
            (level, "RMSSE", r[ok].mean()),
            (level, "WRMSSE", np.average(r[ok], weights=w[ok])),
            (level, "MAE", np.nanmean(np.abs(a - f))),
            (level, "bias_pct", 100 * np.nansum(np.where(np.isnan(a), 0, f - a)) / np.nansum(a)),
        ]
    return pd.DataFrame(rows, columns=["level", "metric", "value"])


def coverage(actual, lower, upper) -> float:
    ok = ~np.isnan(actual)
    return float(((actual >= lower) & (actual <= upper))[ok].mean())
