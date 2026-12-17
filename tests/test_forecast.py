import numpy as np
import pandas as pd
import pytest

from forecast_demo.data import calendar_features, simulate_sales
from forecast_demo.evaluate import bias, rolling_origin_backtest, wape
from forecast_demo.models import CalendarRegression, SeasonalNaive


def test_wape_and_bias_known_values():
    actual, forecast = np.array([100, 100]), np.array([110, 80])
    assert wape(actual, forecast) == pytest.approx(0.15)
    assert bias(actual, forecast) == pytest.approx(-0.05)


def test_simulation_is_reproducible():
    a = simulate_sales("2025-01-01", 60, seed=1)
    b = simulate_sales("2025-01-01", 60, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_good_friday_and_lead_up_are_flagged():
    x = calendar_features(pd.date_range("2025-04-10", "2025-04-18"))
    assert x.loc["2025-04-18", "is_closed"] == 1
    assert x.loc["2025-04-17", "holiday_lead"] == 1          # day before peaks
    assert x.loc["2025-04-10", "holiday_lead"] == 0          # outside the 7-day window


def test_regression_beats_naive_in_backtest():
    df = simulate_sales("2025-01-01", 365)
    naive = rolling_origin_backtest(df, SeasonalNaive)["wape"].mean()
    reg = rolling_origin_backtest(df, CalendarRegression)["wape"].mean()
    assert reg < naive


def test_forecast_has_one_value_per_future_day():
    df = simulate_sales("2025-01-01", 200)
    future = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=30)
    pred = CalendarRegression().fit(df).predict(future)
    assert len(pred) == 30 and pred.notna().all() and (pred > 0).all()
