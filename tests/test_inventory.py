import numpy as np
import pandas as pd
import pytest

from src.inventory import error_sigma, safety_factor, saving_breakdown, simulate, unit_costs

COSTS = {"gross_margin": 0.25, "goodwill_rate": 0.10, "holding_rate_per_day": {"FOODS": 0.01, "HOBBIES": 0.002},
         "review_period_days": 7, "lead_time_days": 3}


def sim(demand, forecast, safety=0.0, initial=5.0, review=7, lead=3):
    n = len(demand)
    return simulate(demand, forecast, np.full(n, safety), np.full(n, initial), review, lead)


def test_perfect_forecast_never_stocks_out_and_ends_each_cycle_empty():
    demand = np.random.default_rng(0).poisson(2, (50, 28)).astype(float)
    # Start with exactly the lead-time demand on hand, so nothing is left over or lost in warm-up.
    r = simulate(demand, demand, np.zeros(50), demand[:, :3].sum(axis=1), 7, 3)
    assert r["short"].sum() == 0
    assert r["held"][:, [6, 13, 20]].sum() == 0
    assert r["days"] == slice(3, 24)


def test_hand_worked_under_forecast():
    # Demand 1/day, forecast 0.5/day, start 3: warm-up uses all 3. Order after day 0: S=5, position 3 -> 2 units.
    r = sim(np.ones((1, 28)), np.full((1, 28), 0.5), initial=3)
    np.testing.assert_array_equal(r["sold"][0, :7], [1, 1, 0, 0, 0, 0, 0])
    assert r["short"][0, :7].sum() == 5


def test_units_balance_and_stock_never_negative():
    rng = np.random.default_rng(1)
    demand = rng.poisson(1.5, (100, 28)).astype(float)
    r = sim(demand, np.full((100, 28), 1.2), safety=2)
    np.testing.assert_allclose(r["sold"] + r["short"], demand[:, r["days"]])
    assert (r["held"] >= 0).all()


def test_more_safety_stock_trades_stockouts_for_holding():
    demand = np.random.default_rng(2).poisson(2, (200, 28)).astype(float)
    low, high = (sim(demand, np.full((200, 28), 2.0), safety=s) for s in (0, 8))
    assert high["short"].sum() < low["short"].sum() and high["held"].sum() > low["held"].sum()


def test_orders_ignore_forecast_outside_their_window():
    demand = np.ones((1, 28))
    a, b = np.ones((1, 28)), np.ones((1, 28))
    b[:, 24:] = 100  # beyond the last complete cycle
    np.testing.assert_array_equal(sim(demand, a)["held"], sim(demand, b)["held"])


def test_costs_and_newsvendor_ratio():
    short, hold = unit_costs(np.array([[10.0]]), ["FOODS"], COSTS)
    assert short[0, 0] == pytest.approx(3.5) and hold[0, 0] == pytest.approx(0.075)
    z = safety_factor(np.array(["FOODS", "HOBBIES"]), COSTS)
    assert z[0] == pytest.approx(1.126, abs=0.01)  # 3.5 / (3.5 + 0.525) = 0.87
    assert z[1] > z[0]


def test_too_long_lead_time_rejected():
    with pytest.raises(ValueError):
        sim(np.ones((1, 28)), np.ones((1, 28)), lead=25)


def test_sigma_is_rmse_with_fallback():
    s = error_sigma(np.array([[1.0, 3.0], [np.nan, np.nan]]), np.zeros((2, 2)))
    assert s[0] == pytest.approx(np.sqrt(5)) and s[1] == s[0]


def test_min_level_restocks_items_with_zero_forecast():
    demand, zero = np.ones((1, 28)), np.zeros((1, 28))
    args = (demand, zero, np.zeros(1), np.zeros(1), 7, 3)
    assert simulate(*args)["sold"].sum() == 0
    assert simulate(*args, min_level=2)["sold"].sum() == 6  # 2 units in each of 3 cycles


def test_saving_breakdown_pairs_series_and_splits_zero_levels():
    df = pd.DataFrame({"policy": ["ma", "ma", "gbm", "gbm"], "segment": ["stopped"] * 4,
                       "zero_level": [True, False, False, False], "demand_units": [5, 0, 5, 0],
                       "total_cost": [10.0, 4.0, 4.0, 2.0]})
    out = saving_breakdown(df, "gbm", "ma")
    assert out.loc[("stopped", True), "saving"] == 6 and out.loc[("stopped", False), "saving"] == 2
    assert out.loc[("stopped", True), "sold_later"] == 1
    assert out["saving_share_pct"].sum() == pytest.approx(100)
