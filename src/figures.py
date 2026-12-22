"""Build every figure in reports/figures from the saved result tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import MODELS, load, origins
from src.data import REPORTS, load_config, load_panel
from src.features import HORIZON

FIG = REPORTS / "figures"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
COLOR = {"lightgbm": BLUE, "seasonal_naive": ORANGE, "moving_average": AQUA, "ets_top_down": YELLOW,
         "lightgbm_quantile_ss": "#6a4ce2", "perfect_forecast": GREY}
LABEL = {"seasonal_naive": "Seasonal naive", "moving_average": "Moving average", "ets_top_down": "ETS top-down",
         "lightgbm": "LightGBM", "lightgbm_quantile_ss": "LightGBM + quantile safety stock",
         "perfect_forecast": "Perfect forecast (bound)"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GREY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titlelocation": "left", "axes.titlesize": 11, "axes.axisbelow": True,
    "grid.color": GRID, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "figure.constrained_layout.use": True})


def finish(fig, name: str, title: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)


def total_forecast(panel, cfg) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    folds = origins(cfg)[1:]
    dates = panel.calendar["date"].to_numpy()
    start = folds[0]
    y = np.nansum(panel.sales[:, start:], axis=0) / 1000
    ax.plot(dates[start : start + len(y)], y, color=INK, lw=2, label="Actual")
    for m in ["moving_average", "lightgbm"]:
        for i, o in enumerate(folds):
            ax.plot(dates[o : o + HORIZON], load(m, o).sum(axis=0) / 1000, color=COLOR[m], lw=2,
                    label=LABEL[m] if i == 0 else None)
    for o in folds:
        ax.axvline(dates[o], color=GREY, lw=0.8, ls=":")
    ax.set_ylabel("Units per day (thousands)")
    ax.set_ylim(0)
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="lower left")
    finish(fig, "01_total_forecast.png", "Total California sales vs 28-day-ahead forecasts (dotted = new forecast)")


def accuracy(metrics) -> None:
    m = metrics[metrics["metric"] == "WRMSSE"].groupby(["level", "model"])["value"].agg(["mean", "min", "max"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, sharex=True)
    for ax, level in zip(axes, ["item", "store", "total"], strict=True):
        d = m.loc[level].loc[MODELS[::-1]]
        ax.barh([LABEL[i] for i in d.index], d["mean"], height=0.55, color=[COLOR[i] for i in d.index])
        ax.hlines(range(len(d)), d["min"], d["max"], color=INK, lw=1)
        for y, (v, hi) in enumerate(zip(d["mean"], d["max"], strict=True)):
            ax.text(hi + 0.02, y, f"{v:.3f}", va="center")
        ax.set_title({"item": "Item-store", "store": "Store", "total": "Total"}[level])
        ax.grid(axis="x")
    axes[0].set_xlim(0, m["max"].max() * 1.2)
    axes[1].set_xlabel("WRMSSE, mean of 4 folds (line = best to worst fold). Lower is better")
    finish(fig, "02_accuracy_by_level.png", "Forecast error by aggregation level")


def costs(summary) -> None:
    d = summary.sort_values("total_cost", ascending=False)
    k = d[["stockout_cost", "holding_cost", "total_cost"]] / 1000
    names = [LABEL[i] for i in d.index]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.barh(names, k["stockout_cost"], height=0.55, color=ORANGE, edgecolor="white", lw=1.5, label="Stockout cost")
    ax.barh(names, k["holding_cost"], left=k["stockout_cost"], height=0.55, color=BLUE, edgecolor="white", lw=1.5,
            label="Holding cost")
    for y, (t, f) in enumerate(zip(k["total_cost"], d["fill_rate"], strict=True)):
        ax.text(t + k["total_cost"].max() * 0.01, y, f"${t:,.0f}k   fill rate {f:.1%}", va="center")
    ax.set_xlim(0, k["total_cost"].max() * 1.27)
    ax.set_xlabel("Simulated cost over 4 folds x 21 days, 12,196 item-stores ($ thousands)")
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.14))
    finish(fig, "03_inventory_cost.png", "What each forecast costs under the same ordering policy")


def service_curve(curve) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in ["seasonal_naive", "moving_average", "ets_top_down", "lightgbm"]:
        d = curve[curve["policy"] == m]
        ax.plot(d["avg_on_hand"] / 1000, 100 * d["fill_rate"], color=COLOR[m], lw=2, marker="o", ms=5, label=LABEL[m])
    ax.set_xlabel("Average stock on hand (thousand units)")
    ax.set_ylabel("Fill rate (% of demand served)")
    ax.grid()
    ax.legend(loc="lower right")
    finish(fig, "04_service_vs_stock.png", "Service bought per unit of stock (up and left is better)")


def coverage_plot(cov) -> None:
    order = ["all", "<0.25/day", "0.25-0.75", "0.75-1.5", "1.5-4", ">4/day"]
    d = cov[cov["method"] == "conformal"].groupby("volume_band")[["coverage", "above_upper"]].mean().loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, goal, title in [(axes[0], "coverage", 80, "Inside the interval (nominal 80%)"),
                                 (axes[1], "above_upper", 10, "Above the upper bound (nominal 10%)")]:
        ax.bar(range(len(order)), 100 * d[col], 0.6, color=BLUE)
        for i, v in enumerate(d[col]):
            ax.text(i, 100 * v + goal * 0.02, f"{100 * v:.1f}", ha="center")
        ax.axhline(goal, color=INK, lw=1, ls="--")
        ax.set_xticks(range(len(order)), ["All", "<0.25", *order[2:-1], ">4"])
        ax.set_xlabel("Mean units sold per day, item-store")
        ax.set_ylabel("% of item-days")
        ax.set_ylim(0, goal * 1.3)
        ax.set_title(title)
    finish(fig, "05_interval_coverage.png", "80% interval: the upper bound is accurate, zeros inflate coverage")


def sensitivity(sens, curve) -> None:
    scale = curve[curve["safety_scale"] != 1].pivot(index="safety_scale", columns="policy", values="total_cost")
    sens = pd.concat([sens, scale.set_axis([f"safety stock x{k:g}" for k in scale.index])])
    saving = 100 * (1 - sens["lightgbm"] / sens["moving_average"])
    names = {"base": "Base case"}
    fig, ax = plt.subplots(figsize=(8, 5.6))
    s = saving[::-1]
    ax.barh([names.get(i, i.replace("_", " ").replace("=", " = ")) for i in s.index], s, height=0.55,
            color=[INK if i == "base" else BLUE for i in s.index])
    for y, v in enumerate(s):
        ax.text(max(v, 0) + 0.15, y, f"{v:.1f}%", va="center")
    ax.axvline(0, color=GREY, lw=1)
    ax.set_xlabel("Total cost saved by LightGBM vs moving average")
    ax.grid(axis="x")
    finish(fig, "06_cost_sensitivity.png", "Does the saving survive different assumptions?")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    config, data = load_config("pipeline"), load_panel()
    total_forecast(data, config)
    accuracy(pd.read_csv(REPORTS / "metrics.csv"))
    costs(pd.read_csv(REPORTS / "inventory_summary.csv", index_col="policy"))
    service_curve(pd.read_csv(REPORTS / "service_curve.csv"))
    coverage_plot(pd.read_csv(REPORTS / "interval_coverage.csv"))
    sensitivity(pd.read_csv(REPORTS / "inventory_sensitivity.csv", index_col="scenario"),
                pd.read_csv(REPORTS / "service_curve.csv"))
    print("\n".join(sorted(p.name for p in FIG.glob("*.png"))))
