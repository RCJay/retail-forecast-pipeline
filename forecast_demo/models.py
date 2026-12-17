"""Two forecasters with the same interface: fit on history, predict a horizon of future dates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import calendar_features

FEATURES = ["t", "weekend", "annual_cos", "annual_sin", "holiday_lead", "is_closed"]


class SeasonalNaive:
    """Baseline: each future day equals the same weekday last week. Any real model must beat this."""

    name = "seasonal_naive"

    def fit(self, history: pd.DataFrame) -> "SeasonalNaive":
        self.last_week_ = history["sales"].iloc[-7:].to_numpy()
        return self

    def predict(self, future_dates: pd.DatetimeIndex) -> pd.Series:
        reps = int(np.ceil(len(future_dates) / 7))
        return pd.Series(np.tile(self.last_week_, reps)[: len(future_dates)], index=future_dates)


class CalendarRegression:
    """Linear regression on log sales with trend, weekday, annual and holiday terms.

    Simple and explainable. Intervals come from simulating future paths with
    resampled residuals, so weekly totals get correct intervals too.
    """

    name = "calendar_regression"

    def fit(self, history: pd.DataFrame) -> "CalendarRegression":
        self.start_ = history.index[0]
        X = self._design(history.index)
        y = np.log1p(history["sales"].to_numpy())
        self.coef_, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.residuals_ = y - X @ self.coef_
        return self

    def predict(self, future_dates: pd.DatetimeIndex) -> pd.Series:
        return pd.Series(np.expm1(self._design(future_dates) @ self.coef_), index=future_dates)

    def simulate(self, future_dates: pd.DatetimeIndex, n_paths: int = 1000, seed: int = 0) -> np.ndarray:
        """Return an (n_paths, horizon) array of possible futures."""
        rng = np.random.default_rng(seed)
        mean = self._design(future_dates) @ self.coef_
        shocks = rng.choice(self.residuals_, size=(n_paths, len(future_dates)), replace=True)
        return np.expm1(mean + shocks)

    def _design(self, dates: pd.DatetimeIndex) -> np.ndarray:
        # Rebuild features on a calendar that starts at the training start, so the
        # trend term `t` keeps counting into the future instead of restarting at 0.
        full = pd.date_range(self.start_, dates[-1], freq="D")
        x = calendar_features(full).loc[dates, FEATURES]
        return np.column_stack([np.ones(len(x)), x.to_numpy()])
