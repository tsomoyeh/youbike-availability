# YouBike Station Availability Prediction (Taipei) — CS 441 Final Project

Predicts the number of available YouBike 2.0 bikes at a Taipei station 30 and 60 minutes
ahead, and the probability that the station will be near-empty (2 bikes or fewer).

## Data

| Use | Source | Period |
|---|---|---|
| Training / validation / dry-run holdout | Public snapshot archive of the official Taipei YouBike 2.0 real-time API, polled every 10 min ([tses89214/youbike-historical-data](https://github.com/tses89214/youbike-historical-data), MIT) | Jan 1 – Jun 22, 2025 |
| **Final test (collected by me)** | Official API ([data.gov.tw #137993](https://data.gov.tw/dataset/137993)) polled every 5 min with `collect_youbike.py` | Dec 2026 |
| Weather (optional features) | Open-Meteo hourly precipitation and temperature, central Taipei | both periods |

The official API only returns the current state, so no historical dataset exists from the city.
The archive is raw API snapshots, not a dataset prepared for machine learning; the test set is
data I collected myself after the training period, so it also measures transfer over 1.5 years.

Study stations: 160 stations, stratified by location type (60 next to MRT stations, 40 at
schools/universities, 60 other), chosen at random (seed 441) among stations that report regularly.

## Splits

| Split | Dates | Purpose |
|---|---|---|
| train | 2025-01-01 → 04-30 | fit models, historical profiles |
| val | 2025-05-01 → 05-31 | early stopping, alert threshold (80% recall) |
| holdout | 2025-06-01 → 06-22 | dry-run test on archive data |
| **test** | Dec 2026 (own collection) | final evaluation, nothing tuned on it |

## Models compared

- **persistence** — bikes in 30/60 min = bikes now (baseline)
- **hist_avg** — average for this station, weekday/weekend, and time of day (baseline)
- **linear** — ridge regression (change in bikes) + logistic regression (near-empty)
- **lgb_full** — LightGBM with own-station history, time, station info, neighbor stations, historical profile (+ weather) — proposed
- **gru** — GRU over the last 2 hours + context features
- Ablations: `lgb_basic` (own history + time only), `lgb_no_nbr`, `lgb_no_prof`, `lgb_no_weather`, `lgb_l2` (squared loss), `lgb_1month` (April only)

Metrics: MAE, RMSE; PR-AUC, precision and recall for near-empty; paired block bootstrap over station-days for significance.

## Run

```bash
pip install -r requirements.txt

# 1. collect test data (keep running for ~1 week; on Mac keep it awake)
caffeinate -i python3 collect_youbike.py        # writes data/slots/*.csv

# 2. everything else
bash download_archive.sh                         # 2025 archive -> raw/  (~450 MB)
bash run_all.sh                                  # features, training, evaluation, final test

# demo
cd src && python3 demo.py MRT
```

Shortcut: trained models, station list and profiles are already in `work/`, so after collecting
data you can skip retraining and run only `cd src && python3 run_test.py`.

Results (tables and figures) are written to `results/`.

## Files

```
collect_youbike.py     test-data collector (official API every 5 min)
download_archive.sh    fetch the 2025 archive
src/config.py          paths, splits, thresholds
src/select_stations.py study stations, neighbors, distance to MRT
src/dataset.py         10-min grid, features, targets (same code for archive and my data)
src/build_hist.py      train / val / holdout tables
src/models.py          baselines, linear, LightGBM, GRU
src/train_models.py    all experiments
src/evaluate.py        metrics, bootstrap tests, figures
src/run_test.py        final test on my collected data
src/fetch_weather.py   weather features
src/demo.py            application demo
```
