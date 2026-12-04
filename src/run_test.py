"""Final evaluation on MY OWN collected data (collect_youbike.py, Dec 2026).

Uses only things fixed before the test period: the station list, the historical profile and
the trained models (all from the 2025 archive). Nothing is re-tuned on the test data.

Usage: python3 run_test.py [--start 2026-12-03] [--end 2026-12-10]
Writes work/test.parquet, work/preds_test.parquet, then runs evaluate.py test.
"""
import argparse
import glob
import json

import joblib
import pandas as pd

import evaluate
from config import RAW_TEST, WORK
from dataset import build_features, load_readings, relevant_stations, to_grid
from models import GRUModel, LGBModel, predict_hist_avg, predict_persistence

MODELS = WORK / "models"


def main(start=None, end=None):
    files = sorted(glob.glob(str(RAW_TEST / "slots/*.csv")))
    if not files:
        raise SystemExit(f"No collected files in {RAW_TEST / 'slots'} - run collect_youbike.py first.")
    days = [f.split("/")[-1][:10] for f in files]
    start, end = start or days[0], end or days[-1]
    print(f"test period {start} .. {end} ({len(days)} collected day files)")

    stations, neighbors, keep = relevant_stations()
    readings = load_readings(RAW_TEST / "slots", start, end, keep)
    bikes, age, cap = to_grid(readings, start, end)
    profile = pd.read_parquet(WORK / "profile.parquet")
    test = build_features(bikes, age, cap, stations, neighbors, profile)
    # drop the first 2 hours (no history yet) and rows after the last collected snapshot
    test = test[test["ts"] >= test["ts"].min() + pd.Timedelta("2h")]
    test.to_parquet(WORK / "test.parquet")
    print(f"{len(test):,} test rows, {test['sno'].nunique()} stations, "
          f"near-empty@30 = {test['empty30'].mean():.3f}")

    info = json.loads((WORK / "model_info.json").read_text())
    preds = {"persistence": predict_persistence(test), "hist_avg": predict_hist_avg(test),
             "linear": joblib.load(MODELS / "linear.joblib").predict(test)}
    for name, meta in info.items():
        feats = meta["features"]
        if not set(feats) <= set(test.columns):
            print(f"skip {name}: test data lacks {sorted(set(feats) - set(test.columns))}")
            continue
        preds[name] = LGBModel.load(str(MODELS / name), feats).predict(test)
    preds["gru"] = GRUModel.load(MODELS / "gru.pt").predict(test)

    out = test[["sno", "ts", "bikes", "cap", "y30", "y60", "empty30", "empty60"]].copy()
    for name, p in preds.items():
        for c in p.columns:
            out[f"{name}__{c}"] = p[c].astype("float64")
    out.to_parquet(WORK / "preds_test.parquet")
    evaluate.main("test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    main(a.start, a.end)
