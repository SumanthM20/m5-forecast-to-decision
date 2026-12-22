import numpy as np
import pytest

from src.metrics import coverage, evaluate, naive_scale, rmsse


def test_scale_ignores_leading_zeros():
    assert naive_scale(np.array([[0, 0, 0, 2, 4, 4.0]]))[0] == pytest.approx(2.0)  # diffs 2, 0


def test_rmsse_known_value_and_naive_is_one():
    r = rmsse(np.array([[1.0, 3.0]]), np.array([[3.0, 1.0]]), np.array([4.0]))
    assert r[0] == pytest.approx(1.0)
    assert np.isnan(rmsse(np.ones((1, 2)), np.ones((1, 2)), np.array([np.nan]))[0])


def test_errors_cancel_when_aggregated():
    actual = np.array([[2.0, 2.0], [2.0, 2.0]])
    forecast = np.array([[3.0, 3.0], [1.0, 1.0]])
    hist = np.array([[1.0, 2, 3], [1, 2, 4]])
    m = evaluate(actual, forecast, hist, np.ones(2), np.array(["a", "a"])).set_index(["level", "metric"])["value"]
    assert m["item", "MAE"] == 1.0
    assert m["store", "MAE"] == 0.0 and m["total", "RMSSE"] == 0.0


def test_coverage_skips_missing():
    assert coverage(np.array([1, 5, np.nan]), np.zeros(3), np.full(3, 2)) == 0.5
