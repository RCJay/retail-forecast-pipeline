"""Simulate one store's daily sales with weekly, annual and holiday effects."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Fixed-date and moving NSW holidays that change shopping. Easter moves each year,
# so it is listed per year rather than computed from a rule.
HOLIDAYS = pd.to_datetime([
    "2025-01-01", "2025-01-27", "2025-04-18", "2025-04-21", "2025-06-09",
    "2025-12-25", "2025-12-26",
    "2026-01-01", "2026-01-26", "2026-04-03", "2026-04-06", "2026-06-08",
    "2026-12-25", "2026-12-26",
    "2027-01-01", "2027-01-26", "2027-03-26", "2027-03-29", "2027-06-14",
])

# Days most NSW supermarkets are shut: Good Friday and Christmas Day.
CLOSED = pd.to_datetime(["2025-04-18", "2025-12-25", "2026-04-03", "2026-12-25", "2027-03-26"])


@dataclass(frozen=True)
class SimParams:
    """Assumptions behind the synthetic data. Every number lives here, not in the code."""

    base_daily: float = 55_000.0      # average weekday sales, $
    annual_growth: float = 0.02       # year-on-year trend
    weekend_lift: float = 0.10        # Saturday and Sunday uplift
    annual_amplitude: float = 0.08    # size of the yearly cycle (peak in late December)
    holiday_lead_days: int = 7        # shoppers start buying this many days ahead
    holiday_lift: float = 0.15        # peak uplift on the day before a holiday
    noise_sd: float = 1_500.0         # day-to-day randomness, $


def holiday_lead_flag(dates: pd.DatetimeIndex, lead_days: int) -> np.ndarray:
    """1.0 on the `lead_days` days before each holiday, ramping up toward the day, else 0.

    Vectorised: compares every date with every holiday at once.
    """
    gap = (HOLIDAYS.values[None, :] - dates.values[:, None]) / np.timedelta64(1, "D")
    in_window = (gap >= 1) & (gap <= lead_days)
    ramp = np.where(in_window, 1 - (gap - 1) / lead_days, 0.0)
    return ramp.max(axis=1)


def calendar_features(dates: pd.DatetimeIndex, lead_days: int = 7) -> pd.DataFrame:
    """Features known in advance for any date, so they can be used for future periods too."""
    doy = dates.dayofyear.to_numpy()
    angle = 2 * np.pi * (doy - 358) / 365.25          # cycle peaks around 24 December
    return pd.DataFrame(
        {
            "t": np.arange(len(dates), dtype=float),
            "weekend": (dates.dayofweek >= 5).astype(float),
            "annual_cos": np.cos(angle),
            "annual_sin": np.sin(angle),
            "holiday_lead": holiday_lead_flag(dates, lead_days),
            "is_closed": dates.isin(CLOSED).astype(float),
        },
        index=dates,
    )


def simulate_sales(start: str, days: int, params: SimParams = SimParams(), seed: int = 42) -> pd.DataFrame:
    """Return a frame of calendar features plus a `sales` column."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    x = calendar_features(dates, params.holiday_lead_days)
    level = params.base_daily * (1 + params.annual_growth / 365 * x["t"])
    multiplier = (
        (1 + params.weekend_lift * x["weekend"])
        * (1 + params.annual_amplitude * x["annual_cos"])
        * (1 + params.holiday_lift * x["holiday_lead"])
        * (1 - 0.9 * x["is_closed"])                     # trading only at a few exempt stores
    )
    sales = level * multiplier + rng.normal(0, params.noise_sd, days)
    return x.assign(sales=np.clip(sales, 0, None))
