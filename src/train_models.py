"""Train every model on the archive training period and save predictions for val + holdout.

Experiments (design decisions varied):
  baselines      persistence, historical average
  linear         ridge / logistic regression, full features
  lgb_full       LightGBM, all features, L1 loss  (proposed)
  lgb_l2         same with squared-error loss
  lgb_no_nbr     without neighbor-station features
  lgb_no_prof    without historical-profile features
  lgb_no_weather without weather (only if weather/taipei_hourly.csv exists)
  lgb_basic      only own-station history + time
  lgb_1month     all features, trained on April 2025 only (amount of training data)
  gru            GRU over the last 2 hours + context features

Usage: python3 train_models.py [--quick]
"""
import json
import sys
import time

import joblib
import pandas as pd

from config import WORK
from models import (GRUModel, LGBModel, LinearModel, feature_set,
                    predict_hist_avg, predict_persistence)

LGB_ROWS = 1_200_000

MODELS = WORK / "models"


def main(quick=False):
    MODELS.mkdir(exist_ok=True)
    train = pd.read_parquet(WORK / "train.parquet")
    val = pd.read_parquet(WORK / "val.parquet")
    hold = pd.read_parquet(WORK / "holdout.parquet")
    if quick:  # smoke test of the whole pipeline
        few = train["sno"].drop_duplicates().sample(8, random_state=0)
        train, val, hold = (d[d["sno"].isin(few)] for d in (train, val, hold))
    # LightGBM variants share one random subsample of the training period (speed on a laptop);
    # lgb_1month uses all April rows instead.
    lgb_train = train.sample(min(len(train), LGB_ROWS), random_state=0)
    has_weather = "precip_mm" in train.columns
    print(f"train {len(train):,}  val {len(val):,}  holdout {len(hold):,}  weather={has_weather}")

    preds = {"val": {}, "holdout": {}}
    info = {}

    def record(name, model_predict):
        for split, df in (("val", val), ("holdout", hold)):
            preds[split][name] = model_predict(df)

    record("persistence", predict_persistence)
    record("hist_avg", predict_hist_avg)

    t = time.time()
    lin = LinearModel(feature_set("full", train.columns)).fit(train)
    record("linear", lin.predict)
    joblib.dump(lin, MODELS / "linear.joblib")
    print(f"linear done ({time.time() - t:.0f}s)")

    lgb_runs = {
        "lgb_full": ("full", "l1", lgb_train),
        "lgb_l2": ("full", "l2", lgb_train),
        "lgb_no_nbr": ("no_nbr", "l1", lgb_train),
        "lgb_no_prof": ("no_prof", "l1", lgb_train),
        "lgb_basic": ("basic", "l1", lgb_train),
        "lgb_1month": ("full", "l1", train[train["ts"] >= "2025-04-01"]),
    }
    if has_weather:
        lgb_runs["lgb_no_weather"] = ("no_weather", "l1", lgb_train)
    for name, (fs, obj, tr) in lgb_runs.items():
        t = time.time()
        feats = feature_set(fs, train.columns)
        m = LGBModel(feats, objective=obj).fit(tr, val)
        record(name, m.predict)
        m.save(str(MODELS / name))
        info[name] = {"features": feats, "best_iter": {h: list(v) for h, v in m.best.items()},
                      "train_rows": len(tr)}
        print(f"{name} done ({time.time() - t:.0f}s) best iters {m.best}")
        if name == "lgb_full":
            gains = {h: pd.Series(m.reg[h].feature_importance("gain"), index=feats) for h in m.reg}
            pd.DataFrame(gains).to_csv(WORK / "lgb_full_importance.csv")

    t = time.time()
    gru = GRUModel(epochs=1 if quick else 4, max_train=50_000 if quick else 500_000).fit(train)
    record("gru", gru.predict)
    gru.save(MODELS / "gru.pt")
    print(f"gru done ({time.time() - t:.0f}s)")

    for split, df in (("val", val), ("holdout", hold)):
        out = df[["sno", "ts", "bikes", "cap", "y30", "y60", "empty30", "empty60"]].copy()
        for name, p in preds[split].items():
            for c in p.columns:
                out[f"{name}__{c}"] = p[c].astype("float64")
        out.to_parquet(WORK / f"preds_{split}.parquet")
    (WORK / "model_info.json").write_text(json.dumps(info, indent=1))
    print("saved predictions")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
