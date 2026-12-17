"""Generate a year of sales, backtest two models, and forecast the next 180 days.

Usage: python run.py   (writes results to ./output)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast_demo.data import simulate_sales
from forecast_demo.evaluate import rolling_origin_backtest
from forecast_demo.models import CalendarRegression, SeasonalNaive

HISTORY_START, HISTORY_DAYS, HORIZON_DAYS = "2025-01-01", 365, 180
OUT = Path("output")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    history = simulate_sales(HISTORY_START, HISTORY_DAYS)

    # 1. Does the model beat the baseline on data it hasn't seen?
    scores = pd.concat(
        rolling_origin_backtest(history, m).assign(model=m.name)
        for m in (SeasonalNaive, CalendarRegression)
    )
    summary = scores.groupby("model")[["wape", "bias"]].mean().round(3)
    summary.to_csv(OUT / "backtest.csv")
    print("Backtest, 4 folds x 28 days:\n", summary, "\n")

    # 2. Forecast 180 days with 1,000 simulated paths, then total by week
    model = CalendarRegression().fit(history)
    future = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=HORIZON_DAYS, freq="D")
    paths = pd.DataFrame(model.simulate(future).T, index=future)
    weekly_paths = paths.resample("W-SUN").sum()                 # sum each path, then take quantiles
    weekly = pd.DataFrame({
        "p10": weekly_paths.quantile(0.1, axis=1),
        "p50": weekly_paths.quantile(0.5, axis=1),
        "p90": weekly_paths.quantile(0.9, axis=1),
    }).round(0)
    weekly.to_csv(OUT / "weekly_forecast.csv")
    print("First 4 weeks of forecast ($):\n", weekly.head(4))

    # 3. One chart
    daily = paths.quantile([0.1, 0.5, 0.9], axis=1).T
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(history.index, history["sales"] / 1000, lw=0.8, label="History")
    ax.plot(daily.index, daily[0.5] / 1000, lw=1.2, label="Forecast (median)")
    ax.fill_between(daily.index, daily[0.1] / 1000, daily[0.9] / 1000, alpha=0.25, label="80% range")
    ax.set_ylabel("Daily sales ($000)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=150)


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
