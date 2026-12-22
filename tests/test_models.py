import numpy as np

from src.data import Panel
from src.features import HORIZON, origin_features, training_set
from src.models import conformal_offsets, ets_top_down, moving_average, seasonal_naive

ORIGIN = 872


def scrambled_future(p: Panel) -> Panel:
    sales = p.sales.copy()
    sales[:, ORIGIN:] = 999
    return Panel(p.meta, sales, p.price, p.calendar)


def test_no_model_or_feature_sees_the_future(panel):
    future = scrambled_future(panel)
    for model in (seasonal_naive, moving_average, ets_top_down):
        np.testing.assert_array_equal(model(panel, ORIGIN), model(future, ORIGIN))
    np.testing.assert_array_equal(origin_features(panel, ORIGIN), origin_features(future, ORIGIN))
    x, y = training_set(future, ORIGIN, 3, 1.0, 0)
    assert y.max() < 999 and len(x) == len(y)


def test_weekday_lag_matches_target_weekday(panel):
    panel.sales[:] = np.arange(panel.sales.shape[1]) % 7  # sales value encodes the weekday
    x = origin_features(panel, ORIGIN)
    expected = (ORIGIN - 1 + np.arange(1, HORIZON + 1)) % 7
    for col in ("weekday_lag_1", "weekday_lag_4", "ly_same_day"):
        np.testing.assert_array_equal(x[col].to_numpy()[:HORIZON], expected)
    np.testing.assert_array_equal(seasonal_naive(panel, ORIGIN)[0], expected)


def test_ets_items_sum_to_group_forecast_scale(panel):
    f = ets_top_down(panel, ORIGIN)
    assert f.shape == (6, HORIZON) and (f >= 0).all()
    assert 0.6 < f[:5].mean() / 2 < 1.4  # Poisson(2) demand


def test_conformal_reaches_target_on_exchangeable_data():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(200, 28))
    lo, hi = np.full_like(y, -0.2), np.full_like(y, 0.2)
    off = conformal_offsets(y, lo, hi, np.zeros(200), 0.2)[:, None]
    new = rng.normal(size=(200, 28))
    assert abs(((new >= lo - off) & (new <= hi + off)).mean() - 0.8) < 0.03


def test_training_targets_end_on_the_fold_origin(panel):
    panel.sales[:] = np.arange(1, panel.sales.shape[1] + 1)  # sales value encodes the day number
    n_origins = 13
    _, y = training_set(panel, ORIGIN, n_origins, 1.0, 0)
    assert y.max() == ORIGIN  # last target is the origin day itself, never later
    assert y.min() == ORIGIN - HORIZON * n_origins + 1
