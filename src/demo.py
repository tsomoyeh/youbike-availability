"""Application demo: "Will my station still have bikes when I get there?"

Uses the latest snapshots from collect_youbike.py (needs at least ~1 hour of collection)
and the trained LightGBM model to forecast the study stations whose name matches a keyword.

Usage: python3 demo.py MRT        (English keyword, e.g. MRT, Univ, Gongguan; Chinese also works)
"""
import os

# LightGBM and PyTorch each ship an OpenMP runtime; on macOS they can deadlock when both use threads
os.environ.setdefault("OMP_NUM_THREADS", "1")
import glob
import json
import sys

import pandas as pd

from config import RAW_TEST, WORK
from dataset import build_features, load_readings, relevant_stations, to_grid
from models import LGBModel


def english_names():
    """English station names from the live API (saved by collect_youbike.py in data/sites/)."""
    files = sorted(glob.glob(str(RAW_TEST / "sites/*.csv")))
    for f in reversed(files):
        d = pd.read_csv(f, dtype={"sno": str})
        if "snaen" in d and d["snaen"].notna().any():
            return d.set_index("sno")["snaen"].str.replace("YouBike2.0_", "", regex=False)
    return pd.Series(dtype=str)


def main(keyword):
    stations, neighbors, keep = relevant_stations()
    en = english_names()
    stations["name_en"] = stations["sno"].map(en)
    hit = stations["sna"].str.contains(keyword, regex=False) | \
        stations["name_en"].fillna("").str.contains(keyword, case=False, regex=False)
    match = stations[stations["study"] & hit]
    if match.empty:
        raise SystemExit(f"No study station matches '{keyword}'. Try e.g. MRT, Univ, Station.")
    days = sorted(f.split("/")[-1][:10] for f in glob.glob(str(RAW_TEST / "slots/*.csv")))
    start = days[-2] if len(days) > 1 else days[-1]
    readings = load_readings(RAW_TEST / "slots", start, days[-1], keep)
    bikes, age, cap = to_grid(readings, start, days[-1])
    bikes = bikes.loc[:readings["infoTime"].max().ceil("10min")]
    age = age.loc[bikes.index]
    df = build_features(bikes, age, cap, stations, neighbors, pd.read_parquet(WORK / "profile.parquet"))
    now = df[df["sno"].isin(match["sno"])].sort_values("ts").groupby("sno").tail(1)

    feats = json.loads((WORK / "model_info.json").read_text())["lgb_full"]["features"]
    p = LGBModel.load(str(WORK / "models/lgb_full"), feats).predict(now)
    names = stations.set_index("sno")["name_en"].fillna(
        stations.set_index("sno")["sna"].str.replace("YouBike2.0_", "", regex=False))
    print(f"\nForecast at {now['ts'].max():%Y-%m-%d %H:%M} (Taipei time)\n")
    print(f"{'Station':<36}  {'now':>3}   {'in 30 min (P empty)':<20} {'in 60 min (P empty)':<20}")
    for i, r in now.iterrows():
        warn = "  << likely empty" if max(p.at[i, "p30"], p.at[i, "p60"]) >= 0.5 else ""
        print(f"{names[r['sno']][:36]:<36}  {int(r['bikes']):>3}   "
              f"{p.at[i, 'r30']:>4.1f} bikes ({p.at[i, 'p30']:>3.0%})     "
              f"{p.at[i, 'r60']:>4.1f} bikes ({p.at[i, 'p60']:>3.0%}){warn}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "MRT")
