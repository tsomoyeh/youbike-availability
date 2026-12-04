#!/usr/bin/env bash
# Full pipeline. Run from the project folder:  bash run_all.sh
# Needs: raw/ (2025 archive, see README) and data/ (your own collection from collect_youbike.py)
set -e
cd "$(dirname "$0")/src"
python3 fetch_weather.py || echo "weather download failed - continuing without weather features"
python3 select_stations.py
python3 build_hist.py
python3 train_models.py
python3 evaluate.py val
python3 evaluate.py holdout
python3 run_test.py          # final test on your own Dec 2026 data
