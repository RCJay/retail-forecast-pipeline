# Forecast pipeline: handoff brief

Read this first. It's the brief for a Claude Code session that will turn this small forecasting example into a portfolio project with a proper pipeline on GitHub.

## Who you're working with

Jeremy has a PhD in cognitive psychology (decision making) and works as a data analyst, mostly retail range and space work. He's moving toward data scientist roles. He wants to **learn** how data pipelines are built and automated, and end up with a portfolio project he can explain line by line. So:

- Explain what you're doing and why at each step, in plain words, before or as you do it.
- Prefer small, readable steps over a big generated drop. He should be able to rewrite or defend every file.
- Ask before choices that change the project's direction, such as which dataset or public vs private repo.
- He writes Python and R. This project is Python.

## What's here now

A small, tested example (about 275 lines), built as a structure reference for interview prep:

- `forecast_demo/data.py`: simulates 1 year of daily sales for one store. Every assumption sits in `SimParams`.
- `forecast_demo/models.py`: two models, a seasonal naive baseline and a calendar regression (log sales on trend, weekend, annual cycle, holiday lead-up, closed days).
- `forecast_demo/evaluate.py`: rolling-origin backtest, 4 folds x 28 days, scored on WAPE and bias.
- `run.py`: backtest, then a 180-day forecast as 1,000 simulated paths totalled by week (P10/P50/P90), writing `output/backtest.csv`, `output/weekly_forecast.csv` and `output/forecast.png`.
- `tests/test_forecast.py`: pytest tests.
- `README.md`: what it does, results, assumptions and limitations.

Run it: `pip install -r requirements.txt`, `python -m pytest -q`, `python run.py`.

## Goal

Flesh this out into a pipeline that runs on GitHub, so the repo itself shows: version control, automated tests, a repeatable pipeline with clear stages, scheduled runs, and accuracy tracking over time.

## Suggested milestones

Work through these in order and check in with Jeremy at the end of each one.

1. **Repo setup.** `git init`, first commit, create the GitHub repo (he may need to run `gh auth login` himself), push. Pin dependencies. Add a short CONTRIBUTING or "how to run" section.
2. **CI on every push.** A GitHub Actions workflow that installs dependencies, runs a linter (for example ruff) and runs pytest on push and pull request. Add the status badge to the README.
3. **Pipeline structure.** Split `run.py` into clear stages: ingest, prepare features, train, backtest, forecast, report. Put settings (dates, horizon, folds) in one config file. One command runs the whole pipeline. Outputs stay out of git.
4. **Real data.** Swap the simulator for a public retail dataset behind the same ingest interface, so the simulator still works for tests. Check the dataset's licence allows a public repo. Discuss options with him before choosing.
5. **Scheduled runs.** A scheduled GitHub Actions workflow that runs the pipeline and uploads the backtest, forecast CSV and chart as artifacts. Optionally publish a small report page with GitHub Pages.
6. **Accuracy tracking.** Save each run's metrics with its date and code version. Fail the run, or flag it, if the model stops beating the seasonal naive baseline on WAPE.
7. **Stretch.** Many series instead of one (store x product), a global model such as LightGBM on lag, calendar and promo features, and hierarchical reconciliation, as the README's next steps describe.

## Ground rules

- Keep the seasonal naive baseline in every comparison. A model has to beat it to count.
- Keep tests passing at every commit, and add tests for each new stage.
- Don't commit data dumps, secrets or generated output.
- Don't push, open pull requests or change repo settings without asking him first.
