"""Small synthetic M5-shaped dataset, so tests and CI never need the Kaggle files."""

import numpy as np
import pandas as pd
import pytest

from src.data import ID_COLS, Panel


@pytest.fixture
def raw():
    days = 21
    cal = pd.DataFrame({
        "date": pd.date_range("2011-01-29", periods=days), "d": np.arange(1, days + 1, dtype="int16"),
        "wm_yr_wk": np.repeat([11101, 11102, 11103], 7), "wday": np.tile(np.arange(1, 8), 3),
        "month": 1, "year": 2011, "snap_CA": [0, 1, 0] * 7,
        "event_name_1": "none", "event_type_1": "none", "event_name_2": "none", "event_type_2": "none"})
    # A sold from day 1 (with real zeros). B launches in week 2; its week-1 zeros are not demand.
    a = [3, 0, 2, 0, 1, 0, 0] * 3
    b = [0] * 7 + [0, 5, 0, 0, 1, 0, 0] * 2
    rows = [[f"{i}_CA_1", i, "D1", "FOODS", "CA_1", "CA", *s] for i, s in [("A", a), ("B", b)]]
    sales = pd.DataFrame(rows, columns=ID_COLS + [f"d_{t}" for t in range(1, days + 1)])
    prices = pd.DataFrame([("CA_1", "A", 11101, 2.0), ("CA_1", "A", 11102, 1.5), ("CA_1", "A", 11103, 2.0),
                           ("CA_1", "B", 11102, 4.0), ("CA_1", "B", 11103, 4.0)],
                          columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return sales, cal, prices


@pytest.fixture
def panel():
    n, days = 6, 900
    rng = np.random.default_rng(0)
    sales = rng.poisson(2, (n, days)).astype("float32")
    sales[5, :850] = np.nan  # late launch
    price = np.where(np.isnan(sales), np.nan, 3.0).astype("float32")
    meta = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "item_id": [f"I{i}" for i in range(n)],
                         "dept_id": ["D1", "D1", "D2"] * 2, "cat_id": "FOODS",
                         "store_id": ["CA_1"] * 3 + ["CA_2"] * 3, "state_id": "CA"})
    dates = pd.date_range("2011-01-29", periods=days + 28)
    cal = pd.DataFrame({"date": dates, "wday": np.arange(days + 28) % 7 + 1, "month": dates.month,
                        "snap_CA": 0, "event_name_1": "none", "event_type_1": "none"})
    return Panel(meta, sales, price, cal)
