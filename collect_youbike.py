"""
YouBike 2.0 (Taipei) station snapshot collector.

Every INTERVAL seconds, fetches the official real-time API and appends one row
per station to data/slots/YYYY-MM-DD.csv (same schema as the
tses89214/youbike-historical-data archive, plus fetch_time).
Station metadata (name, district, lat/lng) is saved once per day to data/sites/.

Run:   pip install requests
       python3 collect_youbike.py
Mac (keep the laptop awake):  caffeinate -i python3 collect_youbike.py
Stop with Ctrl+C. Safe to restart anytime; it only appends.
"""

import csv
import os
import time
from datetime import datetime, timezone, timedelta

import requests

API_URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
INTERVAL = 300  # seconds (5 minutes)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TW = timezone(timedelta(hours=8))

SLOT_FIELDS = ["sno", "total", "available_rent_bikes", "available_return_bikes",
               "infoTime", "srcUpdateTime", "updateTime", "fetch_time"]
SITE_FIELDS = ["sno", "sna", "sarea", "latitude", "longitude", "ar",
               "snaen", "sareaen", "aren", "act"]


def fetch(retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(API_URL, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network hiccup: wait and retry
            print(f"  fetch failed ({attempt + 1}/{retries}): {e}")
            time.sleep(10)
    return None


def append_rows(path, fields, rows):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(os.path.join(OUT_DIR, "slots"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "sites"), exist_ok=True)
    print(f"Collecting every {INTERVAL // 60} min into {OUT_DIR}  (Ctrl+C to stop)")

    while True:
        start = time.time()
        now = datetime.now(TW)
        data = fetch()
        if data:
            stamp = now.strftime("%Y-%m-%d %H:%M:%S")
            for d in data:
                d["fetch_time"] = stamp
                if "total" not in d and "Quantity" in d:  # live API names capacity "Quantity"
                    d["total"] = d["Quantity"]
            day = now.strftime("%Y-%m-%d")
            append_rows(os.path.join(OUT_DIR, "slots", f"{day}.csv"), SLOT_FIELDS, data)

            site_path = os.path.join(OUT_DIR, "sites", f"{day}.csv")
            if not os.path.exists(site_path):
                append_rows(site_path, SITE_FIELDS, data)

            print(f"{stamp}  saved {len(data)} stations")
        else:
            print(f"{now:%Y-%m-%d %H:%M:%S}  skipped (API unreachable)")

        time.sleep(max(0, INTERVAL - (time.time() - start)))


if __name__ == "__main__":
    main()
