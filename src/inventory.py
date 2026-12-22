"""Inventory simulation: turn each model's forecast errors into dollars.

Policy: periodic-review order-up-to, simulated per item-store, with lost sales.
  order-up-to level S = forecast demand over (lead time + review period) + safety stock
  safety stock        = z * sigma * sqrt(lead time + review period)
sigma is the RMSE of the same model's own daily errors on the previous 28-day window, so a less
accurate model must carry more stock. z comes from the newsvendor ratio Cu / (Cu + Co).

python -m src.inventory
"""

import copy
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.backtest import MODELS, load, origins
from src.data import REPORTS, load_config, load_panel
from src.features import HORIZON


def unit_costs(price, category, costs: dict):
    """Dollar cost per unit short, and per unit held for one day."""
    short = price * (costs["gross_margin"] + costs["goodwill_rate"])
    rate = np.array([costs["holding_rate_per_day"][c] for c in category])
    rate = rate.reshape(rate.shape + (1,) * (np.ndim(price) - 1))
    return short, price * (1 - costs["gross_margin"]) * rate


def safety_factor(category, costs: dict) -> np.ndarray:
    """Newsvendor z: Cu = cost of one lost unit, Co = holding one spare unit for a review cycle."""
    z = {}
    for c in np.unique(category):
        cu, h = unit_costs(np.array([1.0]), [c], costs)
        co = h[0] * costs["review_period_days"]
        z[c] = NormalDist().inv_cdf(float(cu[0] / (cu[0] + co)))
    return np.array([z[c] for c in category])


def simulate(demand, forecast, safety, initial, review: int, lead: int, min_level: int = 0) -> dict:
    """Simulate whole order cycles; all arrays are (n_series, horizon) except safety and initial (n_series,).

    Orders are placed after close on days 0, R, 2R... (day 0 = forecast origin) and are on the shelf from
    day order+L+1. Only days covered by complete cycles are returned, so every model is scored on the
    same days and no order needs a forecast beyond the horizon. min_level is a floor on the order-up-to level.
    """
    cycles = (demand.shape[1] - lead) // review
    if cycles < 1:
        raise ValueError("lead time + review period exceed the forecast horizon")
    on_hand = initial.astype(float).copy()
    pipeline = np.zeros((len(demand), lead + cycles * review + 1))  # units arriving before opening of day t
    start = lead + 1
    sold, short, held, levels = [], [], [], []
    for t in range(0, lead + cycles * review + 1):
        if t > 0:
            on_hand += pipeline[:, t]
            s = np.minimum(on_hand, demand[:, t - 1])
            on_hand = on_hand - s
            if t >= start:
                sold.append(s)
                short.append(demand[:, t - 1] - s)
                held.append(on_hand.copy())
        if t % review == 0 and t // review < cycles:
            target = np.ceil(forecast[:, t : t + lead + review].sum(axis=1) + safety - 1e-6)
            target = np.maximum(target, min_level)
            levels.append(target)
            position = on_hand + pipeline[:, t + 1 :].sum(axis=1)
            pipeline[:, t + lead + 1] += np.maximum(target - position, 0)
    return {"sold": np.stack(sold, 1), "short": np.stack(short, 1), "held": np.stack(held, 1),
            "levels": np.stack(levels, 1),
            "days": slice(start - 1, start - 1 + cycles * review)}


def error_sigma(actual, forecast) -> np.ndarray:
    """Daily RMSE per series; series without history get the median."""
    err = actual - forecast
    n = (~np.isnan(err)).sum(axis=1)
    sigma = np.sqrt(np.nansum(err**2, axis=1) / np.maximum(n, 1))
    return np.where(n > 0, sigma, np.median(sigma[n > 0]))


def run(panel, cfg: dict, costs: dict, safety_scale: float = 1.0) -> pd.DataFrame:
    """One row per fold, policy and item-store with units and dollars. safety_scale multiplies z."""
    category = panel.meta["cat_id"].to_numpy()
    review, lead = costs["review_period_days"], costs["lead_time_days"]
    span = np.sqrt(review + lead)
    z = safety_factor(category, costs) * safety_scale
    z90 = NormalDist().inv_cdf(cfg["intervals"]["upper"])
    os_, out = origins(cfg), []
    for fold, (prev, o) in enumerate(zip(os_[:-1], os_[1:], strict=True), start=1):
        demand = np.nan_to_num(panel.sales[:, o : o + HORIZON])
        price = panel.price[:, o : o + HORIZON]
        recent = np.nansum(panel.sales[:, o - 28 : o], axis=1) / 28
        half_year = np.nansum(panel.sales[:, o - 182 : o], axis=1) / np.maximum(
            (~np.isnan(panel.sales[:, o - 182 : o])).sum(axis=1), 1)
        segment = np.select(
            [recent == 0, recent < 0.5 * half_year, recent > 1.5 * half_year],
            ["no sales in last 28 days", "falling (<0.5x half-year mean)", "rising (>1.5x half-year mean)"], "stable")
        initial = np.ceil(recent * costs["initial_days_of_cover"])

        policies = {}
        for m in MODELS:
            sigma = error_sigma(panel.sales[:, prev:o], load(m, prev))
            policies[m] = (load(m, o), z * sigma * span)
        mean = load("lightgbm", o)
        daily_sd = np.maximum(load("lgbm_upper", o) - mean, 0)[:, : review + lead] / z90
        policies["lightgbm_quantile_ss"] = (mean, z * np.sqrt((daily_sd**2).sum(axis=1)))
        policies["perfect_forecast"] = (demand, np.zeros(len(demand)))

        for name, (forecast, safety) in policies.items():
            sim = simulate(demand, forecast, safety, initial, review, lead, costs["min_shelf_units"])
            cu, h = unit_costs(np.nan_to_num(price[:, sim["days"]]), category, costs)
            cycle_ok = (sim["short"].reshape(len(demand), -1, review).sum(axis=2) == 0).mean(axis=1)
            out.append(pd.DataFrame({
                "fold": fold, "policy": name, "item_id": panel.meta["item_id"],
                "category": category, "segment": segment,
                "demand_units": demand[:, sim["days"]].sum(axis=1),
                "short_units": sim["short"].sum(axis=1), "avg_on_hand": sim["held"].mean(axis=1),
                "stockout_cost": (sim["short"] * cu).sum(axis=1), "holding_cost": (sim["held"] * h).sum(axis=1),
                "zero_level": (sim["levels"] == 0).all(axis=1),
                "cycles_no_stockout": cycle_ok, "series": 1}))
    df = pd.concat(out, ignore_index=True)
    df["total_cost"] = df["stockout_cost"] + df["holding_cost"]
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Totals over folds. fill_rate = units served / units demanded."""
    s = df.groupby("policy", sort=False).sum(numeric_only=True)
    s["fill_rate"] = 1 - s["short_units"] / s["demand_units"]
    s["cycle_service"] = s["cycles_no_stockout"] / s["series"]
    s["avg_on_hand"] = s["avg_on_hand"] / df["fold"].nunique()
    bound = df.loc[df["policy"] == "perfect_forecast", "total_cost"].sum()
    s["cost_of_error"] = s["total_cost"] - bound  # what a perfect forecast would have saved
    return s[["stockout_cost", "holding_cost", "total_cost", "cost_of_error",
              "fill_rate", "cycle_service", "avg_on_hand"]]


def savings_interval(df: pd.DataFrame, model: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Percent total cost saved by `model` vs every other policy, 95% CI from resampling whole items.

    Captures which items happen to be in the range, not how results vary between seasons.
    """
    cost = df.pivot_table(index="item_id", columns="policy", values="total_cost", aggfunc="sum")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(cost), np.full(len(cost), 1 / len(cost)), size=n_boot)
    boot = pd.DataFrame(weights @ cost.to_numpy(), columns=cost.columns)
    rows = []
    for other in cost.columns.drop([model, "perfect_forecast"]):
        b = 100 * (1 - boot[model] / boot[other])
        rows.append((other, 100 * (1 - cost[model].sum() / cost[other].sum()), *b.quantile([0.025, 0.975])))
    return pd.DataFrame(rows, columns=["compared_to", "saving_pct", "ci_low", "ci_high"])


def savings_by_fold(df: pd.DataFrame, model: str) -> pd.DataFrame:
    cost = df.pivot_table(index="fold", columns="policy", values="total_cost", aggfunc="sum")
    others = cost.columns.drop([model, "perfect_forecast"])
    return 100 * (1 - cost[[model]].to_numpy() / cost[others])


def saving_breakdown(df: pd.DataFrame, model: str, other: str) -> pd.DataFrame:
    """Where the saving comes from: by sales trend, and whether `other` had an order-up-to level of 0."""
    a = df[df["policy"] == other].reset_index(drop=True)  # run() keeps the same series order per policy
    b = df[df["policy"] == model].reset_index(drop=True)
    a["saving"] = a["total_cost"] - b["total_cost"]
    a["sold_later"] = a["demand_units"] > 0
    out = a.groupby(["segment", "zero_level"]).agg(
        series_folds=("saving", "size"), sold_later=("sold_later", "sum"), saving=("saving", "sum"))
    out["saving_share_pct"] = 100 * out["saving"] / out["saving"].sum()
    return out


def service_by_category(df: pd.DataFrame, costs: dict) -> pd.DataFrame:
    """Share of order cycles without a stockout, next to the newsvendor target."""
    g = df.groupby(["category", "policy"])[["cycles_no_stockout", "series"]].sum()
    out = (g["cycles_no_stockout"] / g["series"]).unstack()
    z = safety_factor(out.index.to_numpy(), costs)
    out.insert(0, "target", [NormalDist().cdf(v) for v in z])
    return out


def scenarios(costs: dict):
    yield "base", costs
    for key, values in costs["sensitivity"].items():
        for v in values:
            c = copy.deepcopy(costs)
            if key == "holding_multiplier":
                c["holding_rate_per_day"] = {k: r * v for k, r in c["holding_rate_per_day"].items()}
            else:
                c[key] = v
            yield f"{key}={v}", c


def main() -> None:
    cfg, costs, panel = load_config("pipeline"), load_config("costs"), load_panel()
    sens = []
    for name, c in scenarios(costs):
        df = run(panel, cfg, c)
        if name == "base":
            detail = df.drop(columns=["item_id", "segment", "zero_level"])
            detail = detail.groupby(["fold", "policy", "category"], sort=False).sum()
            detail.to_csv(REPORTS / "inventory_detail.csv", float_format="%.4f")
            seg = df.pivot_table(index="segment", columns="policy", values="total_cost", aggfunc="sum")
            seg.insert(0, "series_folds", df[df["policy"] == "lightgbm"].groupby("segment").size())
            seg.to_csv(REPORTS / "cost_by_segment.csv", float_format="%.2f")
            print(seg.round(0).to_string())
            for table, name_ in [(savings_by_fold(df, "lightgbm"), "savings_by_fold"),
                                 (saving_breakdown(df, "lightgbm", "moving_average"), "saving_breakdown"),
                                 (service_by_category(df, c), "service_by_category")]:
                table.to_csv(REPORTS / f"{name_}.csv", float_format="%.4f")
                print(table.round(3).to_string())
            ci = savings_interval(df, "lightgbm")
            ci.to_csv(REPORTS / "savings_ci.csv", index=False, float_format="%.3f")
            print(ci.round(2).to_string())
            summary = summarise(df)
            summary.to_csv(REPORTS / "inventory_summary.csv", float_format="%.4f")
            print(summary.round(3).to_string())
            by_fold = df.pivot_table(index="fold", columns="policy", values="total_cost", aggfunc="sum")
            print(by_fold.round(0).to_string())
        sens.append(summarise(df)["total_cost"].rename(name))
    sens = pd.concat(sens, axis=1).T.rename_axis("scenario")
    sens.to_csv(REPORTS / "inventory_sensitivity.csv", float_format="%.2f")
    print(sens.round(0).to_string())

    # Service vs stock trade-off: same policy, more or less safety stock. Does not depend on dollar assumptions.
    curve = pd.concat([summarise(run(panel, cfg, costs, k)).reset_index().assign(safety_scale=k)
                       for k in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)])
    curve.to_csv(REPORTS / "service_curve.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
