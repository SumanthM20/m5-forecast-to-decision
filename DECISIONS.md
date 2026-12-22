# Design decisions

Each entry gives the choice, the alternatives, the reason, and what could go wrong. The results are explained in
plain English at the end.

## Data

### 1. Subset: all of California
- **Alternatives:** all 10 stores; one category; a random sample of items.
- **Why:** 4 stores and 12,196 series fit on a laptop, while keeping all three categories and a real
  item, store and total hierarchy.
- **Tradeoff:** results may not carry over to Texas or Wisconsin.
- **What could go wrong:** SNAP days differ by state. The code reads each state's own SNAP column, so other
  subsets should work, but only California has been run.

### 2. An item is launched in the first week it has a price
- **Alternatives:** keep all zeros; start at the first non-zero sale.
- **Why:** M5 records zeros for items not yet on the shelf. Training on them teaches the model that demand is
  zero. A price is direct evidence that the item was on offer. This removed about 5.1 million rows. Total units in
  the processed data equal the raw file exactly (29,196,717), so no sales were lost.
- **Tradeoff:** an item can have a price before stock arrives, leaving a few false zeros.
- **Detail:** the RMSSE scale starts at the first non-zero sale, following the M5 definition.

### 3. Zeros after launch are kept as demand
- **Alternatives:** treat long runs of zeros as stockouts and mask them.
- **Why:** M5 has no stock data. Any rule for guessing stockouts would add an assumption that cannot be checked.
- **What could go wrong:** true demand is understated for items that ran out. See "Where the saving comes from".

### 4. Long parquet files, then a wide array
- **Alternatives:** one large pandas table; Polars or DuckDB.
- **Why:** the long format suits joins and inspection. Lags and rolling means are simpler and faster on an
  array with one row per series and one column per day. Building one store at a time, with small number
  types, keeps memory low.
- **Tradeoff:** two representations to understand.

## Backtesting and metrics

### 5. Four 28-day folds plus one earlier window
- **Alternatives:** random cross-validation; a single holdout.
- **Why:** random splits would train on the future. A single holdout could be lucky. The extra window, starting
  at day 1802, is used for tuning and for calibrating fold 1, so no scored fold influences a setting.
- **Tradeoff:** the folds are consecutive, covering February to May 2016. They say nothing about Christmas.

### 6. RMSSE, WRMSSE with three levels, MAE and bias
- **Alternatives:** MAPE; the full 12-level WRMSSE.
- **Why:** MAPE is undefined when sales are zero, which is over half of this data. RMSSE scales each series by
  how much it normally changes from day to day, so items can be compared. The weights reflect dollar sales.
- **What could go wrong:** MAE rewards forecasting the median, which is often zero for slow items. RMSE-type
  metrics reward the mean, which is what inventory needs. That is why MAE is reported but not used to choose.

## Models

### 7. Two baselines with different strengths
- Seasonal naive repeats last week. It captures the weekly pattern but copies noise.
- The 28-day moving average smooths noise but ignores weekdays. It is good for single items and poor for totals.

### 8. ETS on store-department totals, split down to items
- **Alternatives:** ETS per item; ARIMA; Croston's method for intermittent demand.
- **Why:** single items are too sparse for a weekly pattern to be estimated well. The 28 store-department totals
  are smooth. Each item gets its share of the last 28 days of department sales.
- **Tradeoff:** items in a department share one shape, and a stopped item gets a share of zero.
- **Detail:** stores close at Christmas, so that day is replaced with the same weekday a week earlier.

### 9. One global LightGBM model
- **Alternatives:** a model per item, store or department; deep learning.
- **Why:** items share patterns such as weekends, SNAP days and price cuts, and a global model learns them from
  all series. Gradient-boosted trees were also the dominant choice among top M5 entries.
- **Tradeoff:** less tailored to unusual items.

### 10. Direct multi-horizon training, with features frozen at the forecast date
- **Alternatives:** recursive forecasting, which feeds predictions back in; using only lags of 28 days or more;
  28 separate models.
- **Why:** each training row is "standing at date T, predict T+h", with h as a feature. Every sales feature uses
  data up to T. This rules out leakage, avoids compounding errors, and still uses the most recent week. A test
  overwrites all future sales with 999 and checks that features and forecasts do not change.
- **Tradeoff:** the model must learn how the value of recent data fades as h grows.

### 11. Future prices, events and SNAP days are inputs
- **Why:** a retailer sets its own prices and knows the calendar.
- **What could go wrong:** if prices change within the 28 days in reaction to sales, the backtest is slightly
  optimistic. The baselines do not use prices at all.

### 12. Squared-error loss, 400 rounds
- **Alternatives:** Tweedie and Poisson losses, both natural for counts and popular in M5.
- **Values tried:** each loss at 100, 200, 300 and 400 rounds, 12 combinations in total. All folds were then trained
  with squared error at 400 rounds.
- **Why:** the three losses were compared on the tuning window by WRMSSE averaged over the three levels.
  Squared error scored 0.673, Poisson 0.703 and Tweedie 0.723 at their best. Item-level scores were almost equal
  (0.807 to 0.812). The gap came from totals, where Poisson and Tweedie under-forecast more.
- **Tradeoff:** 400 was the largest value tried and still the best for squared error, so the optimum may lie higher. Only
  loss and rounds were tuned, on one window. See `reports/tuning.csv`.

### 13. One year of training dates, half the rows
- **Why:** 13 training dates, 28 days apart, use each day of the last year once as a target. Sampling half the
  rows gives about 2.2 million and keeps memory low.
- **Tradeoff:** the model sees each yearly event once.

## Prediction intervals

### 14. Quantile LightGBM plus conformal calibration
- **Alternatives:** assume normal errors; bootstrap; conformal around the point forecast.
- **Why:** quantile models let interval width differ by item and day. Conformal calibration adjusts the width using
  errors from the previous window, separately for five sales-volume bands.
- **What happened:** calibration changed almost nothing. Sales are whole numbers and mostly zero, so many actuals
  sit exactly on a bound and the correction works out as zero.
- **What could go wrong:** the formal conformal guarantee assumes past and future errors are exchangeable. Time
  series break that, so coverage is measured on each fold rather than assumed.

## Inventory simulation

### 15. Weekly order-up-to policy, 3-day lead time, lost sales
- **Alternatives:** daily review; a fixed reorder point; backorders.
- **Why:** it is a standard retail policy and uses the forecast directly. Each order must last until the next one
  arrives, which is 7 + 3 = 10 days. Shoppers who find an empty shelf usually do not wait, so sales are lost.
- **Detail:** only days 4 to 24 of each fold are scored. These are three complete order cycles, so no order needs a
  forecast beyond 28 days. All models start with the same stock.
- **Forecasts are not refreshed.** Orders are placed on days 0, 7 and 14, and all three read from the single forecast
  made at the fold origin. The alternative is to forecast again before each order. One forecast per fold keeps the
  simulation on the same 28-day forecasts that the accuracy metrics score, and avoids retraining three times as often.
- **What could go wrong:** later orders use staler information than a real store would have. This may favour LightGBM,
  because a refreshed moving average would notice a stopped item selling again.
- **Tradeoff:** no case packs, minimum orders, shelf limits or expiry dates.

### 16. Safety stock from each model's own past errors
- **Formula:** z x daily error x square root of 10. The error is the model's RMSE for that item in the previous window.
- **Alternatives:** the same safety stock for everyone, which would hide much of the value of accuracy.
- **Tradeoff:** it assumes normal, independent errors. The error estimate uses only 28 days per item.
- **Extra variant:** "LightGBM + quantile safety stock" takes the spread from the 90% quantile model instead. It
  cost 0.6% less.

### 17. Service level follows from the costs
- **Alternatives:** choose 95% for everything.
- **Why:** the newsvendor rule balances the cost of being one unit short (Cu) against holding one spare unit for a
  week (Co): target = Cu / (Cu + Co). This gives 87% for food and 97% for the rest. Food is lower because it spoils.
- **Check against the target** (share of order cycles with no stockout, `reports/service_by_category.csv`):

| Category | Target | LightGBM | LightGBM + quantile | Moving average | ETS | Seasonal naive |
|---|---|---|---|---|---|---|
| Food | 87.0% | 86.2% | 86.8% | 85.6% | 84.8% | 84.9% |
| Household | 97.1% | 95.1% | 95.6% | 93.6% | 93.3% | 94.2% |
| Hobbies | 97.1% | 95.9% | 96.1% | 94.2% | 94.0% | 94.6% |

  Every policy falls short, by more at the 97% targets than for food. Likely reasons are that demand has a longer
  right tail than the normal curve, and that error estimated from 28 days is noisy. Neither was tested separately.

### 18. Cost assumptions
All are in `config/costs.yaml`, and none come from Walmart.

| Assumption | Value | Reasoning |
|---|---|---|
| Gross margin | 25% | roughly typical of a large general retailer |
| Goodwill loss | 10% of price | placeholder for annoyed customers and lost baskets |
| Food holding cost | 1% of unit cost per day | mostly spoilage |
| Other holding cost | 0.2% per day | capital, space and markdown |

**What could go wrong:** these set the dollar totals. The sensitivity table varies each one, giving savings of 5.3% to
10.6%. Scaling safety stock from 0.25x to 2x gives 3.6% to 8.6%, so the full range is 3.6% to 10.6%. The service curve
(figure 4) compares stock and service without using dollar totals, though the balance of safety stock between
categories still follows from the cost ratios.

### 19. A perfect-forecast bound
A policy that knows the future still costs $74k, because weekly deliveries mean holding stock. Subtracting that
isolates what forecast errors cost.

## Engineering

### 20. Small and flat
- `tasks.py` replaces a Makefile, since `make` is not standard on Windows.
- Tests use synthetic data, so GitHub Actions runs without the Kaggle files.
- No experiment tracker, database or container. One laptop run produces everything.

## Results in plain English

**Accuracy.** LightGBM was the most accurate on average at every level by WRMSSE. The lead over ETS was modest: 1.7%
for single items and 7.5% for the total. It was not consistent. In fold 1, ETS won at store and total level, and also
on item-store RMSSE (0.7101 vs 0.7116) and MAE (1.056 vs 1.071). LightGBM's MAE in that fold was even slightly worse
than the moving average's (1.069). ETS had the lower item-store MAE in fold 2 as well. A simple statistical model on
aggregated data is a serious competitor here.

**Why levels differ.** The moving average is decent for single items and the worst for totals. For one item, noise
hides the weekly pattern. Added over thousands of items, noise cancels and the missing weekend peak is exposed.

**Cost.** LightGBM cost $258k, against $280k for the moving average and $298k for seasonal naive. Compared with the
moving average, stockout cost fell 13% and holding cost fell 4%. After subtracting the unavoidable $74k, the cost of
forecast error fell from $206k to $184k, or 10%.

**Fold by fold.** LightGBM was cheaper in every fold, by 5.3%, 7.5%, 8.5% and 9.4% against the moving average
(`reports/savings_by_fold.csv`).

**What the confidence interval means.** The 95% interval of 6.5% to 8.8% comes from resampling the 3,049 items 2,000
times with replacement, keeping each item's stores and folds together. Forecasts and folds stay fixed. It does not
capture variation over time, such as another season or year. With four consecutive folds, that uncertainty cannot be
estimated well, and the real uncertainty is wider than the interval.

**Accuracy is not cost.** ETS was more accurate than the moving average, but no cheaper. The policy uses 10-day
sums, where getting the weekday right matters less. ETS also shares the moving average's blind spot, described next.

**Where the saving comes from.** Series fall into four groups by recent sales:

| Group | Share of series | Saving vs moving average |
|---|---|---|
| No sales in the last 28 days | 8% | $9.2k |
| Falling to under half of the half-year mean | 6% | $6.4k |
| Rising to over 1.5x the half-year mean | 15% | $2.2k |
| Stable | 71% | $3.7k |

Together, the first two groups give 72% of the saving, for two different reasons:

- **Stopped items (43% of the saving).** The moving average forecasts zero for all 3,703 of these cases (one series in
  one fold). That does not always mean no order, because safety stock depends on errors in the previous window. If the
  item sold shortly before that window, the past error is above zero.
  - In 2,380 cases (64%) the past error is also zero, so the order-up-to level is 0 and nothing is ordered. In 1,166 of
    these the item sold again and every sale was lost. These cases give 36% of the total saving.
  - In the other 1,323 cases the policy keeps some safety stock. They give only 7% of the saving.
- **Falling items (30% of the saving).** The order-up-to level is never zero here. It is just too low: the moving
  average projects the recent slump forward, and demand often recovers.

LightGBM looks at longer history and keeps more stock in both groups. A plausible cause is an item that was out of stock and came back, but M5
cannot confirm it. The split is in `reports/saving_breakdown.csv`.

This matters for honesty. A store with a minimum-display rule would avoid part of that loss without any machine
learning. With a floor of 1 unit the saving is 6.7%, and with 3 units it is 5.3%.

**Intervals.** The 80% interval covered 87% of outcomes. For slow items the lower bound is zero, and sales cannot go
below zero, so almost all misses are on the upper side. That side was exceeded 10.7% of the time against a target
of 10%. For items selling over 4 a day, coverage was 80.4%.
