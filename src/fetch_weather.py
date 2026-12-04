"""Download hourly Taipei weather (precipitation, temperature) from Open-Meteo (free, no API key).

Covers the archive period (Jan-Jun 2025) and the test period (Dec 2026).
Recent days that the archive API does not have yet are filled from the forecast API's past days.
Writes weather/taipei_hourly.csv with columns: time, precip_mm, temp_c

Run on your own computer (needs internet): python3 fetch_weather.py
After it, rerun build_hist.py and train_models.py so the models can use weather.
"""
from datetime import date, timedelta

import pandas as pd
import requests

from config import WEATHER_CSV

LAT, LON = 25.04, 121.54   # central Taipei
H = "precipitation,temperature_2m"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"


def get(url, **params):
    r = requests.get(url, params=dict(latitude=LAT, longitude=LON, hourly=H, timezone="Asia/Taipei", **params), timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({"time": pd.to_datetime(h["time"]), "precip_mm": h["precipitation"], "temp_c": h["temperature_2m"]})


def main():
    today = date.today()
    parts = [get(ARCHIVE, start_date="2025-01-01", end_date="2025-06-30")]
    try:
        parts.append(get(ARCHIVE, start_date="2026-11-25", end_date=str(today - timedelta(days=1))))
    except Exception as e:
        print(f"archive API for recent days failed ({e}); using forecast API only")
    parts.append(get(FORECAST, past_days=21, forecast_days=1))
    w = pd.concat(parts).dropna().drop_duplicates("time", keep="first").sort_values("time")
    WEATHER_CSV.parent.mkdir(exist_ok=True)
    w.to_csv(WEATHER_CSV, index=False)
    print(f"saved {len(w)} hours to {WEATHER_CSV}")


if __name__ == "__main__":
    main()
