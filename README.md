# M5 Forecast-to-Decision

**What is a better demand forecast worth in dollars?** This project forecasts daily unit sales for Walmart's
four California stores in the M5 dataset, then feeds each model's forecasts into the same inventory policy and
compares the simulated cost of stockouts and excess stock.

**Result:** LightGBM cut simulated inventory cost by **7.7%** against a 28-day moving average (95% CI 6.5% to
8.8%) and by **13.5%** against a seasonal naive forecast. The dollar figures rest on assumed margins and
holding costs, because M5 contains none. Across 16 alternative settings the saving against the moving average
ranged from **3.6% to 10.6%**. The low end is a policy with only a quarter of the safety stock.

![Cost by model](reports/figures/03_inventory_cost.png)

## Results

Means over 4 rolling-origin folds of 28 days (1 Feb to 22 May 2016), 12,196 item-store series.
WRMSSE weights each series by recent dollar sales. Lower is better.

| Model | WRMSSE item-store | WRMSSE store | WRMSSE total | MAE item-store | Simulated cost | Cost of forecast error* | Fill rate |
|---|---|---|---|---|---|---|---|
| Seasonal naive | 1.099 | 0.651 | 0.565 | 1.305 | $298k | $224k | 93.6% |
| Moving average (28 days) | 0.860 | 1.134 | 1.146 | 1.102 | $280k | $206k | 93.8% |
| ETS top-down | 0.838 | 0.532 | 0.442 | 1.083 | $280k | $206k | 93.5% |
| **LightGBM** | **0.824** | **0.514** | **0.408** | **1.082** | **$258k** | **$184k** | **94.4%** |
| LightGBM + quantile safety stock | same forecast | | | | $257k | $183k | 94.4% |
| Perfect forecast (bound) | 0 | 0 | 0 | 0 | $74k | $0 | 100% |

\* Simulated cost minus the $74k that even a perfect forecast incurs, because a store ordering weekly must hold
some stock between deliveries. Costs cover 4 folds of 21 scored days each; they are not annualised.

What the numbers say:

- **Accuracy and cost do not rank models the same way.** ETS beats the moving average on accuracy at every
  level, yet costs the same.
- **LightGBM's accuracy lead over ETS is small and not consistent.** It is 1.7% on item-store WRMSSE. In fold 1,
  ETS was better at store and total level, and also on item-store RMSSE (0.7101 vs 0.7116) and MAE (1.056 vs
  1.071). ETS also had the lower item-store MAE in fold 2. LightGBM won item-store WRMSSE in all four folds.
- **Most of the saving comes from a minority of items.** About 72% of the saving against the moving average comes
  from 14% of series: 43% from items with no sales in the last 28 days, and 30% from items whose sales had more
  than halved (shares are rounded). The moving average orders too little for both, and nothing at all for 64% of the stopped ones.
  If stores always stock at least 3 units, the saving falls to 5.3%.
- **The 80% interval covers 87% of outcomes.** The upper bound, which matters for stock, is close to nominal:
  10.7% of days exceed it, against a target of 10%.

### Saving in each fold

Total simulated cost saved by LightGBM:

| Fold (forecast start) | vs moving average | vs ETS | vs seasonal naive |
|---|---|---|---|
| 1 (1 Feb 2016) | 5.3% | 5.2% | 11.2% |
| 2 (29 Feb 2016) | 7.5% | 6.8% | 13.6% |
| 3 (28 Mar 2016) | 8.5% | 10.3% | 15.5% |
| 4 (25 Apr 2016) | 9.4% | 9.2% | 13.7% |
| All | 7.7% | 7.9% | 13.5% |

The 95% CI resamples the 3,049 items with replacement, keeping each item's stores and folds together. It shows how
much the result depends on which items are in the range. It does **not** capture variation over time: the four
folds are fixed, consecutive and from one season. The spread in this table is the only evidence on that.

### Service level against target

Share of order cycles with no stockout. The target is the newsvendor ratio from the cost assumptions.

| Category | Target | LightGBM | Moving average | ETS | Seasonal naive |
|---|---|---|---|---|---|
| Food | 87.0% | 86.2% | 85.6% | 84.8% | 84.9% |
| Household | 97.1% | 95.1% | 93.6% | 93.3% | 94.2% |
| Hobbies | 97.1% | 95.9% | 94.2% | 94.0% | 94.6% |

Every model falls short of its target. LightGBM comes closest in all three categories.

| Accuracy by level | Service per unit of stock |
|---|---|
| ![Accuracy](reports/figures/02_accuracy_by_level.png) | ![Service curve](reports/figures/04_service_vs_stock.png) |

| Interval coverage | Cost sensitivity |
|---|---|
| ![Coverage](reports/figures/05_interval_coverage.png) | ![Sensitivity](reports/figures/06_cost_sensitivity.png) |

![Total forecast](reports/figures/01_total_forecast.png)

## Data

[Kaggle M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy): daily unit
sales, weekly prices and a calendar with events and SNAP (food benefit) days, 2011 to 2016. The data is not in
this repository. The default subset is California: 4 stores and 3,049 items. Change it in
`config/pipeline.yaml`.

## Approach

1. **Data.** Reshape to one row per item, store and day; join calendar and prices. Days before an item first has
   a price are dropped, since the item was not on sale. Zeros after launch are kept.
2. **Backtest.** Four 28-day folds. An earlier fifth window is used only to choose LightGBM settings and to
   calibrate fold 1. No scored fold was used for tuning.
3. **Models.** Seasonal naive, 28-day moving average, ETS per store-department split down to items, and one global
   LightGBM with lag, rolling, weekday, price, event and SNAP features. Every sales feature stops at the
   forecast date.
   Training used squared-error loss and 400 rounds, the best of three losses and 100, 200, 300 or 400 rounds.
4. **Intervals.** LightGBM quantile models at 10% and 90%, with conformal calibration on the previous window.
5. **Inventory simulation.** Weekly orders, 3-day lead time, lost sales. All three orders in a fold use the one
   forecast made at its start. Each model's safety stock depends on its own errors in the previous window. All
   cost assumptions are in
   [`config/costs.yaml`](config/costs.yaml).

Reasoning and alternatives: [DECISIONS.md](DECISIONS.md).

## Key assumptions

| Assumption | Value |
|---|---|
| Gross margin | 25% of price |
| Extra loss per unit short | 10% of price |
| Holding cost per day | 1% of unit cost for food, 0.2% for household and hobbies |
| Review period, lead time | 7 days, 3 days |

## How to run

Needs Python 3.12. Works on Windows, macOS and Linux; `make` is not required.

1. Download the M5 files from Kaggle and put `calendar.csv`, `sell_prices.csv` and
   `sales_train_evaluation.csv` in `data/raw/`.
2. Run:

```bash
python tasks.py setup      # create .venv and install packages
python tasks.py all        # data, train, evaluate
python tasks.py test       # ruff + pytest, needs no Kaggle data
```

On a 16 GB laptop (i7-1360P), data preparation took about 1 minute, training 8 to 9 minutes and evaluation about
1 minute. The individual steps are `data`, `tune`, `train` and `evaluate`.

```
config/      pipeline settings and cost assumptions
src/         data, features, models, metrics, backtest, tune, inventory, figures
tests/       unit tests on synthetic data
notebooks/   walkthrough of data and results
reports/     result tables (CSV) and figures
```

## Limitations

- **Costs are assumptions.** The percentage comparison is more reliable than the dollar amounts.
- **Sales are not demand.** An out-of-stock day is recorded as low or zero sales, and M5 does not flag it.
- **One season, one state.** The folds cover February to May 2016. Holiday performance is untested. The
  confidence interval does not capture variation over time.
- **One forecast is reused for all three orders, which may favour LightGBM.** The orders on days 0, 7 and 14 of a
  fold all use the forecast made on day 0. A real store would update it weekly, and a refreshed moving average would
  notice a stopped item selling again. The saving could then be smaller.
- **Tuning stopped early.** The chosen squared-error (L2) model was still improving at 400 rounds, the largest value
  tried, so its best setting may lie higher. Only the loss and number of rounds were tuned.
- **Simple safety stock.** The formula assumes normal, independent daily errors, which slow-moving items violate.
- **WRMSSE here is a reduced version** using 3 levels, not the 12 in the competition. It cannot be compared with
  the Kaggle leaderboard.

## License

The code is available under the [MIT License](LICENSE). The M5 data is not covered by it: the data follows the
[Kaggle competition rules](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules) and is not in this
repository.
