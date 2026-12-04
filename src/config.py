"""Shared settings for the YouBike availability project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_HIST = ROOT / "raw"                 # archive: raw/slots/*.csv, raw/sites/*.csv
RAW_TEST = ROOT / "data"                # my own collection: data/slots/*.csv, data/sites/*.csv
WORK = ROOT / "work"                    # intermediate files
RESULTS = ROOT / "results"              # tables and figures
WEATHER_CSV = ROOT / "weather" / "taipei_hourly.csv"   # optional, from fetch_weather.py

STEP_MIN = 10                 # time grid resolution (minutes)
HORIZONS = {"30": 3, "60": 6} # minutes ahead -> number of steps
EMPTY_THRESHOLD = 2           # "near-empty" = 2 or fewer bikes
NEIGHBOR_RADIUS_M = 500
STALE_MINUTES = 60            # a reading older than this is treated as missing

# Historical archive splits (time-based, no shuffling)
TRAIN = ("2025-01-01", "2025-04-30")
VAL = ("2025-05-01", "2025-05-31")
HOLDOUT = ("2025-06-01", "2025-06-22")   # dry-run test on archive data

# Taiwan public holidays / long weekends in the archive period and test period
HOLIDAYS = [
    "2025-01-01",
    *[f"2025-01-{d}" for d in range(25, 32)], *[f"2025-02-0{d}" for d in range(1, 3)],
    "2025-02-28", "2025-03-01", "2025-03-02",
    "2025-04-03", "2025-04-04", "2025-04-05", "2025-04-06",
    "2025-05-30", "2025-05-31", "2025-06-01",
]

SEED = 441
