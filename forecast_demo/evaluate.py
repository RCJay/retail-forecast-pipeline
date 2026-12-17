"""Accuracy metrics and a rolling-origin backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error: total absolute error / total actual. Safe with zero days."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(actual - forecast).sum() / actual.sum())


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Positive = over-forecasting (waste risk), negative = under-forecasting (out-of-stock risk)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float((forecast - actual).sum() / actual.sum())


def rolling_origin_backtest(df: pd.DataFrame, make_model, horizon: int = 28, folds: int = 4) -> pd.DataFrame:
    """Refit on everything before each cut-off and score the next `horizon` days.

    Cut-offs step back from the end of the data, so no fold ever trains on its own test days.
    """
    rows = []
    for k in range(folds, 0, -1):
        cut = len(df) - k * horizon
        train, test = df.iloc[:cut], df.iloc[cut: cut + horizon]
        assert train.index.max() < test.index.min(), "leakage: training data overlaps the test window"
        pred = make_model().fit(train).predict(test.index)
        rows.append({
            "fold_start": test.index[0].date(),
            "wape": wape(test["sales"], pred),
            "bias": bias(test["sales"], pred),
        })
    return pd.DataFrame(rows)
