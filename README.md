# Daily sales forecast: a small, testable example

[![CI](https://github.com/RCJay/retail-forecast-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/RCJay/retail-forecast-pipeline/actions/workflows/ci.yml)

Starter skeleton for interview prep. Rewrite it in your own way before you show it, so you can explain every line.

## What it does

1. Simulates one year of daily sales for one store (`forecast_demo/data.py`). Every assumption sits in `SimParams`.
2. Backtests two models over four 28-day windows the model never saw (`forecast_demo/evaluate.py`):
   - **Seasonal naive:** next week repeats last week. The baseline any model has to beat.
   - **Calendar regression:** log sales on trend, weekend, annual cycle, holiday lead-up and closed days (`forecast_demo/models.py`).
3. Forecasts the next 180 days as 1,000 simulated paths, then totals each path by week, so weekly P10/P50/P90 ranges are correct.

## How to run

Needs Python 3.11 or later (tested on 3.13).

```
# 1. Make an isolated environment so this project's packages don't clash with others
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the exact package versions the project was tested with
pip install -r requirements-dev.txt

# 3. Check everything works, then run the pipeline
python -m pytest -q
python run.py                      # writes output/backtest.csv, output/weekly_forecast.csv, output/forecast.png
```

`requirements.txt` holds what the pipeline needs to run; `requirements-dev.txt` adds the testing and linting tools. Both pin exact versions, so a run today and a run in six months use the same code.

## Working on it

- Keep `ruff check .` and `python -m pytest -q` passing before every commit, and add a test for each new piece. CI runs both on every push and pull request (`.github/workflows/ci.yml`); lint rules live in `ruff.toml`.
- Never commit generated files: `output/` and `.venv/` are in `.gitignore`.
- Make one change per commit, with a message that says what changed and why.

## Results on the simulated data

| Model | WAPE | Bias |
| --- | --- | --- |
| Seasonal naive | 4.8% | -1.6% |
| Calendar regression | 1.8% | +0.1% |

WAPE is total absolute error over total sales; bias above zero means over-forecasting.
The regression wins easily because the data was generated from the same kind of formula. Real data would be harder.

## Assumptions

- Weekends sell 10% more; a yearly cycle peaks around 24 December.
- Sales build over the 7 days before a public holiday; Good Friday and Christmas Day are closed.
- 2% growth a year; $1,500 daily noise.

## Limitations and next steps

- One store, one series. In practice: thousands of store x product series, so a global model (for example LightGBM on lag, calendar and promo features) with hierarchical reconciliation.
- No promotions, price changes, weather or ranging events.
- One year of history can't separate the yearly cycle from trend well; two or more years would.
- Production would add a scheduled pipeline, versioned models and accuracy monitoring by category.
