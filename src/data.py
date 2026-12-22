"""Data pipeline: raw M5 CSVs -> long parquet (one file per store) -> wide panel for modelling."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LONG = ROOT / "data" / "processed" / "long"
FORECASTS = ROOT / "data" / "processed" / "forecasts"
REPORTS = ROOT / "reports"

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_config(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))


def load_calendar(path: Path = RAW / "calendar.csv") -> pd.DataFrame:
    cal = pd.read_csv(path, parse_dates=["date"])
    cal["d"] = cal["d"].str[2:].astype("int16")
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        cal[c] = cal[c].fillna("none")
    return cal


def load_sales(subset: dict, path: Path = RAW / "sales_train_evaluation.csv") -> pd.DataFrame:
    day_cols = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith("d_")]
    df = pd.read_csv(path, dtype=dict.fromkeys(day_cols, "int16"))
    for key, col in [("states", "state_id"), ("stores", "store_id"), ("categories", "cat_id")]:
        if subset.get(key):
            df = df[df[col].isin(subset[key])]
    if df.empty:
        raise ValueError(f"Subset {subset} matches no series")
    return df.reset_index(drop=True)


def load_prices(stores, path: Path = RAW / "sell_prices.csv") -> pd.DataFrame:
    chunks = pd.read_csv(path, chunksize=1_000_000, dtype={"sell_price": "float32"})
    return pd.concat([c[c["store_id"].isin(stores)] for c in chunks], ignore_index=True)


def make_long(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Melt one store to long format, join calendar and prices, drop pre-launch days.

    An item is launched in the first week it has a price in that store. Earlier zeros mean
    "not on the shelf", not "no demand", so those rows are removed. Zeros after launch are kept.
    """
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(id_vars=ID_COLS, value_vars=day_cols, var_name="d", value_name="sales")
    long["d"] = long["d"].str[2:].astype("int16")
    for c in ID_COLS:
        long[c] = long[c].astype("category")

    cal = calendar.copy()
    state = sales["state_id"].iloc[0]
    cal["snap"] = cal[f"snap_{state}"].astype("int8")
    cal = cal[["d", "date", "wm_yr_wk", "wday", "month", "year", "snap",
               "event_name_1", "event_type_1", "event_name_2", "event_type_2"]]
    cal = cal.astype({c: "category" for c in cal.columns if c.startswith("event")})
    cal = cal.astype({"wday": "int8", "month": "int8", "year": "int16", "wm_yr_wk": "int16"})
    long = long.merge(cal, on="d", how="left", validate="m:1")

    launch = prices.groupby("item_id")["wm_yr_wk"].min()
    by_code = launch.reindex(long["item_id"].cat.categories).to_numpy()
    launch_week = by_code[long["item_id"].cat.codes]  # NaN (never priced) compares False -> dropped
    long = long[long["wm_yr_wk"] >= launch_week]

    p = prices[["item_id", "wm_yr_wk", "sell_price"]].astype({"wm_yr_wk": "int16"})
    p["item_id"] = pd.Categorical(p["item_id"], categories=long["item_id"].cat.categories)
    return long.merge(p, on=["item_id", "wm_yr_wk"], how="left", validate="m:1")


def build_long() -> None:
    subset = load_config("pipeline")["subset"]
    calendar, sales = load_calendar(), load_sales(subset)
    stores = sales["store_id"].unique()
    prices = load_prices(stores)
    LONG.mkdir(parents=True, exist_ok=True)
    for old in LONG.glob("*.parquet"):  # generated cache; a changed subset must not mix with it
        old.unlink()
    for store in stores:  # one store at a time keeps peak memory low
        long = make_long(sales[sales["store_id"] == store], calendar,
                         prices[prices["store_id"] == store])
        long.to_parquet(LONG / f"{store}.parquet", index=False)
        print(f"{store}: {len(long):,} rows, zero share {(long['sales'] == 0).mean():.1%}, "
              f"missing price {long['sell_price'].isna().sum():,}, "
              f"dropped pre-launch {(sales['store_id'] == store).sum() * 1941 - len(long):,}")


@dataclass
class Panel:
    """Wide view: row i = item-store series, column t = day d_(t+1). NaN = not launched yet."""

    meta: pd.DataFrame
    sales: np.ndarray
    price: np.ndarray
    calendar: pd.DataFrame


def to_panel(long: pd.DataFrame, calendar: pd.DataFrame) -> Panel:
    n_days = int(long["d"].max())
    meta = long[ID_COLS].drop_duplicates("id").astype(str).sort_values("id").reset_index(drop=True)
    row = pd.Index(meta["id"]).get_indexer(long["id"].cat.categories)[long["id"].cat.codes]
    col = long["d"].to_numpy() - 1
    sales = np.full((len(meta), n_days), np.nan, dtype="float32")
    price = sales.copy()
    sales[row, col] = long["sales"]
    price[row, col] = long["sell_price"]
    return Panel(meta, sales, price, calendar)


def load_panel() -> Panel:
    cols = [*ID_COLS, "d", "sales", "sell_price"]
    files = sorted(LONG.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No processed data. Run: python tasks.py data")
    calendar = load_calendar()
    parts = [to_panel(pd.read_parquet(f, columns=cols), calendar) for f in files]
    return Panel(pd.concat([p.meta for p in parts], ignore_index=True),
                 np.vstack([p.sales for p in parts]), np.vstack([p.price for p in parts]), calendar)


if __name__ == "__main__":
    build_long()
