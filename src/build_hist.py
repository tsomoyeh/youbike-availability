"""Build train / val / holdout feature tables from the public archive (Jan-Jun 2025)."""
import pandas as pd

from config import HOLDOUT, RAW_HIST, TRAIN, VAL, WORK
from dataset import build_features, build_profile, load_readings, relevant_stations, to_grid


def main():
    stations, neighbors, keep = relevant_stations()
    start, end = TRAIN[0], HOLDOUT[1]
    print(f"loading {len(keep)} stations, {start} .. {end}")
    readings = load_readings(RAW_HIST / "slots", start, end, keep)
    print(f"{len(readings):,} readings")
    bikes, age, cap = to_grid(readings, start, end)

    study = [s for s in stations.loc[stations["study"], "sno"] if s in bikes.columns]
    train_grid = bikes.loc[TRAIN[0]:TRAIN[1]]
    profile = build_profile(train_grid, study)
    profile.to_parquet(WORK / "profile.parquet")
    cap.rename("cap").to_frame().to_parquet(WORK / "capacity.parquet")

    df = build_features(bikes, age, cap, stations, neighbors, profile)
    day = df["ts"].dt.strftime("%Y-%m-%d")
    for name, (a, b) in {"train": TRAIN, "val": VAL, "holdout": HOLDOUT}.items():
        part = df[(day >= a) & (day <= b)]
        part.to_parquet(WORK / f"{name}.parquet")
        print(f"{name:8s} {len(part):>10,} rows  {part['sno'].nunique()} stations  "
              f"near-empty@30={part['empty30'].mean():.3f}")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
