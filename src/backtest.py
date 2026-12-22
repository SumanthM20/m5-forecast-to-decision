"""Rolling-origin backtest. Trains models, stores forecasts, scores them.

python -m src.backtest train [baselines|lgbm|intervals ...]
python -m src.backtest evaluate
"""

import sys
import time

import numpy as np
import pandas as pd

from src.data import FORECASTS, REPORTS, load_config, load_panel
from src.features import HORIZON, origin_features
from src.metrics import coverage, evaluate
from src.models import (
    conformal_offsets,
    ets_top_down,
    lgbm_dataset,
    moving_average,
    predict_lgbm,
    seasonal_naive,
    train_lgbm,
    volume_groups,
)

MODELS = ["seasonal_naive", "moving_average", "ets_top_down", "lightgbm"]
BASELINES = {"seasonal_naive": seasonal_naive, "moving_average": moving_average, "ets_top_down": ets_top_down}
OBJECTIVE = {"objective": "l2"}  # chosen by src.tune on the calibration window, see reports/tuning.csv


def origins(cfg: dict) -> list[int]:
    """First origin is the tuning/calibration window; the rest are scored folds."""
    bt = cfg["backtest"]
    if bt["horizon"] != HORIZON:
        raise ValueError("Features assume a 28-day horizon")
    return [bt["last_day"] - HORIZON * k for k in range(bt["n_folds"] + 1, 0, -1)]


def save(name: str, origin: int, forecast: np.ndarray) -> None:
    FORECASTS.mkdir(parents=True, exist_ok=True)
    np.save(FORECASTS / f"{name}_{origin}.npy", forecast.astype("float32"))


def load(name: str, origin: int) -> np.ndarray:
    return np.load(FORECASTS / f"{name}_{origin}.npy")


def train(stages: set[str]) -> None:
    cfg, panel = load_config("pipeline"), load_panel()
    lcfg, icfg = cfg["lightgbm"], cfg["intervals"]
    for o in origins(cfg):
        t = time.time()
        if "baselines" in stages:
            for name, model in BASELINES.items():
                save(name, o, model(panel, o))
        if stages & {"lgbm", "intervals"}:
            data, x = lgbm_dataset(panel, o, lcfg), origin_features(panel, o)
            if "lgbm" in stages:
                model = train_lgbm(data, lcfg, lcfg["rounds"], **OBJECTIVE)
                save("lightgbm", o, predict_lgbm(model, x))
                gain = pd.Series(model.feature_importance("gain"), model.feature_name(), name="gain")
                gain.sort_values(ascending=False).to_csv(FORECASTS / f"importance_{o}.csv")
            if "intervals" in stages:
                for q in ("lower", "upper"):
                    model = train_lgbm(data, lcfg, icfg["rounds"], objective="quantile", alpha=icfg[q])
                    save(f"lgbm_{q}", o, predict_lgbm(model, x))
        print(f"origin {o}: {'+'.join(sorted(stages))} in {time.time() - t:.0f}s", flush=True)


def evaluate_all() -> None:
    cfg, panel = load_config("pipeline"), load_panel()
    stores = panel.meta["store_id"].to_numpy()
    out = []
    for fold, o in enumerate(origins(cfg)[1:], start=1):
        actual, history = panel.sales[:, o : o + HORIZON], panel.sales[:, :o]
        revenue = np.nansum(panel.sales[:, o - 28 : o] * panel.price[:, o - 28 : o], axis=1)
        for name in MODELS:
            m = evaluate(actual, load(name, o), history, revenue, stores)
            out.append(m.assign(fold=fold, origin=o, model=name))
    REPORTS.mkdir(exist_ok=True)
    tidy = pd.concat(out)[["fold", "origin", "model", "level", "metric", "value"]]
    tidy.to_csv(REPORTS / "metrics.csv", index=False, float_format="%.5f")
    print(tidy.groupby(["level", "metric", "model"])["value"].mean().unstack().round(4).to_string())


def evaluate_intervals() -> None:
    """Coverage of the 80% interval, raw and after conformal calibration on the previous window."""
    cfg, panel = load_config("pipeline"), load_panel()
    alpha = 1 - (cfg["intervals"]["upper"] - cfg["intervals"]["lower"])
    bands = ["<0.25/day", "0.25-0.75", "0.75-1.5", "1.5-4", ">4/day"]
    os_, rows = origins(cfg), []
    for fold, (prev, o) in enumerate(zip(os_[:-1], os_[1:], strict=True), start=1):
        actual, groups = panel.sales[:, o : o + HORIZON], volume_groups(panel, o)
        lo, hi = load("lgbm_lower", o), load("lgbm_upper", o)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        off_prev = conformal_offsets(panel.sales[:, prev:o], load("lgbm_lower", prev),
                                     load("lgbm_upper", prev), volume_groups(panel, prev), alpha)
        by_band = {g: off_prev[volume_groups(panel, prev) == g][0] for g in np.unique(groups)}
        off = np.array([by_band[g] for g in groups])[:, None]
        clo, chi = np.maximum(lo - off, 0), np.maximum(hi + off, 0)
        for method, a, b in [("raw", lo, hi), ("conformal", clo, chi)]:
            for g in [None, *np.unique(groups)]:
                r = slice(None) if g is None else groups == g
                rows.append((fold, method, "all" if g is None else bands[g],
                             coverage(actual[r], a[r], b[r]), float((b[r] - a[r]).mean()),
                             float(np.nanmean(np.where(np.isnan(actual[r]), np.nan, actual[r] > b[r])))))
    df = pd.DataFrame(rows, columns=["fold", "method", "volume_band", "coverage", "mean_width", "above_upper"])
    df.to_csv(REPORTS / "interval_coverage.csv", index=False, float_format="%.4f")
    print(df.groupby(["volume_band", "method"])[["coverage", "mean_width", "above_upper"]].mean().round(3))


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train(set(sys.argv[2:]) or {"baselines", "lgbm", "intervals"})
    elif sys.argv[1:] == ["evaluate"]:
        evaluate_all()
        evaluate_intervals()
    else:
        sys.exit(__doc__)
