"""Choose LightGBM objective and rounds on the calibration window only (never on a scored fold)."""

import numpy as np
import pandas as pd

from src.backtest import origins
from src.data import REPORTS, load_config, load_panel
from src.features import HORIZON, origin_features
from src.metrics import evaluate
from src.models import lgbm_dataset, predict_lgbm, train_lgbm

CANDIDATES = {
    "tweedie_1.1": {"objective": "tweedie", "tweedie_variance_power": 1.1},
    "poisson": {"objective": "poisson"},
    "l2": {"objective": "l2"},
}

if __name__ == "__main__":
    cfg, panel = load_config("pipeline"), load_panel()
    o = origins(cfg)[0]
    data, x = lgbm_dataset(panel, o, cfg["lightgbm"]), origin_features(panel, o)
    revenue = np.nansum(panel.sales[:, o - 28 : o] * panel.price[:, o - 28 : o], axis=1)
    rows = []
    for name, objective in CANDIDATES.items():
        model = train_lgbm(data, cfg["lightgbm"], 400, **objective)
        for rounds in (100, 200, 300, 400):
            m = evaluate(panel.sales[:, o : o + HORIZON], predict_lgbm(model, x, rounds),
                         panel.sales[:, :o], revenue, panel.meta["store_id"].to_numpy())
            rows.append(m.assign(objective=name, rounds=rounds))
        print(name, "done", flush=True)
    REPORTS.mkdir(exist_ok=True)
    df = pd.concat(rows).pivot_table(index=["objective", "rounds"], columns=["level", "metric"], values="value")
    df.columns = ["_".join(c) for c in df.columns]
    df.round(4).to_csv(REPORTS / "tuning.csv")
    print(df[["item_RMSSE", "item_WRMSSE", "item_MAE", "store_RMSSE", "total_RMSSE", "total_bias_pct"]].round(4))
