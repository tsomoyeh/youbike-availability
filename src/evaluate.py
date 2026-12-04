"""Metrics, significance tests and figures for a prediction file.

Usage: python3 evaluate.py <split>      split = val | holdout | test
Reads  work/preds_<split>.parquet
Writes results/<split>_metrics.csv, results/<split>_significance.csv, results/<split>_*.png

Metrics (per horizon 30/60 min), all on the same rows for every model:
  MAE, RMSE (bike counts); PR-AUC, precision and recall (near-empty <= 2 bikes).
  Precision/recall use a per-model alert threshold fixed on the validation set so that
  recall there is 80% (the target from the proposal); test shows whether it holds.
Significance: paired block bootstrap, resampling station-days (rows from the same station
on the same day move together), comparing each model to lgb_full: 1000 resamples for MAE,
100 for PR-AUC. A difference is significant at 5% when its 95% CI excludes 0.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from config import HORIZONS, RESULTS, SEED, WORK

REFERENCE = "lgb_full"
ORDER = ["persistence", "hist_avg", "linear", "gru", "lgb_basic", "lgb_no_nbr", "lgb_no_prof",
         "lgb_no_weather", "lgb_1month", "lgb_l2", "lgb_full", "lgb_adapted"]


def model_names(df):
    names = sorted({c.split("__")[0] for c in df.columns if "__" in c})
    return [m for m in ORDER if m in names] + [m for m in names if m not in ORDER]


def common_rows(df, models, h):
    cols = [f"y{h}"] + [f"{m}__r{h}" for m in models] + [f"{m}__p{h}" for m in models]
    return df.dropna(subset=cols)


TARGET_RECALL = 0.80


def recall_thresholds(models):
    """Per model/horizon: highest score threshold reaching 80% recall on the validation set."""
    import json
    saved = WORK / "alert_thresholds.json"
    if not (WORK / "preds_val.parquet").exists():
        return {tuple(k.split("|")): v for k, v in json.loads(saved.read_text()).items()}
    val = pd.read_parquet(WORK / "preds_val.parquet")
    th = {}
    for h in HORIZONS:
        for m in models:
            if f"{m}__p{h}" not in val:
                continue
            v = val.dropna(subset=[f"{m}__p{h}", f"empty{h}"])
            pos = np.sort(v.loc[v[f"empty{h}"] == 1, f"{m}__p{h}"].to_numpy())[::-1]
            th[(m, h)] = float(pos[int(np.ceil(TARGET_RECALL * len(pos))) - 1])
    saved.write_text(json.dumps({f"{m}|{h}": v for (m, h), v in th.items()}, indent=1))
    return th


def metrics_table(df, models):
    th = recall_thresholds(models)
    rows = []
    for h in HORIZONS:
        d = common_rows(df, models, h)
        y, e = d[f"y{h}"].to_numpy(), d[f"empty{h}"].to_numpy().astype(int)
        for m in models:
            r, p = d[f"{m}__r{h}"].to_numpy(), d[f"{m}__p{h}"].to_numpy()
            pred = (p >= th.get((m, h), 0.5)).astype(int)
            rows.append(dict(horizon=int(h), model=m, n=len(d),
                             MAE=np.mean(np.abs(r - y)), RMSE=np.sqrt(np.mean((r - y) ** 2)),
                             PR_AUC=average_precision_score(e, p),
                             precision=precision_score(e, pred, zero_division=0),
                             recall=recall_score(e, pred, zero_division=0)))
    t = pd.DataFrame(rows)
    for h in HORIZONS:
        base = t.loc[(t.horizon == int(h)) & (t.model == "persistence"), "MAE"].iloc[0]
        t.loc[t.horizon == int(h), "MAE_vs_persistence_%"] = 100 * (1 - t.loc[t.horizon == int(h), "MAE"] / base)
    return t


def bootstrap(df, models, n_boot=1000):
    rng = np.random.default_rng(SEED)
    rows = []
    for h in HORIZONS:
        d = common_rows(df, models, h).copy()
        d["block"] = d["sno"] + "_" + d["ts"].dt.strftime("%Y%m%d")
        blocks = d["block"].astype("category").cat.codes.to_numpy()
        nb = blocks.max() + 1
        y = d[f"y{h}"].to_numpy()
        e = d[f"empty{h}"].to_numpy().astype(int)
        # per-block sums of absolute error -> fast MAE bootstrap
        abs_err = {m: np.bincount(blocks, np.abs(d[f"{m}__r{h}"].to_numpy() - y), nb) for m in models}
        cnt = np.bincount(blocks, minlength=nb)
        # PR-AUC bootstrap on a block subsample (exact recomputation is expensive)
        order = np.argsort(blocks, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt)])
        rows_of = lambda ks: np.concatenate([order[starts[k]:starts[k + 1]] for k in ks])
        for m in models:
            if m == REFERENCE:
                continue
            diffs, auc_diffs = [], []
            for b in range(n_boot):
                w = np.bincount(rng.integers(0, nb, nb), minlength=nb)
                mae_m = (abs_err[m] * w).sum() / (cnt * w).sum()
                mae_r = (abs_err[REFERENCE] * w).sum() / (cnt * w).sum()
                diffs.append(mae_m - mae_r)
                if b < 100:  # PR-AUC is slower to recompute; 100 resamples
                    rows_idx = rows_of(rng.integers(0, nb, nb))
                    if e[rows_idx].sum() > 0:
                        auc_diffs.append(average_precision_score(e[rows_idx], d[f"{REFERENCE}__p{h}"].to_numpy()[rows_idx])
                                         - average_precision_score(e[rows_idx], d[f"{m}__p{h}"].to_numpy()[rows_idx]))
            diffs, auc_diffs = np.array(diffs), np.array(auc_diffs)
            rows.append(dict(horizon=int(h), model=m, vs=REFERENCE,
                             MAE_diff=diffs.mean(), MAE_diff_CI_low=np.percentile(diffs, 2.5),
                             MAE_diff_CI_high=np.percentile(diffs, 97.5),
                             p_value_MAE=min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
                             PRAUC_gain_of_ref=auc_diffs.mean(),
                             PRAUC_gain_CI_low=np.percentile(auc_diffs, 2.5),
                             PRAUC_gain_CI_high=np.percentile(auc_diffs, 97.5)))
    return pd.DataFrame(rows)


def plots(df, models, split):
    RESULTS.mkdir(exist_ok=True)
    # MAE by hour of day, 30-minute horizon
    d = common_rows(df, models, "30")
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in [x for x in ["persistence", "hist_avg", "linear", "gru", "lgb_full"] if x in models]:
        g = (d[f"{m}__r30"] - d["y30"]).abs().groupby(d["ts"].dt.hour).mean()
        ax.plot(g.index, g.values, marker="o", ms=3, label=m)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (bikes), 30 min ahead")
    ax.set_title(f"Error by hour of day ({split})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_mae_by_hour.png", dpi=150)
    plt.close(fig)

    # precision-recall curves, 30 min
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for m in [x for x in ["persistence", "hist_avg", "linear", "gru", "lgb_full"] if x in models]:
        pr, rc, _ = precision_recall_curve(d["empty30"].astype(int), d[f"{m}__p30"])
        ax.plot(rc, pr, label=m)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Near-empty in 30 min ({split})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_pr_curve.png", dpi=150)
    plt.close(fig)


def example_plot(df, split, model="lgb_full"):
    """One station over two days: actual vs 30-min-ahead predictions (good for the video)."""
    d = df.dropna(subset=["y30", f"{model}__r30"])
    busy = d.groupby("sno")["y30"].std().sort_values().index[-len(d["sno"].unique()) // 4]
    s = d[d["sno"] == busy].sort_values("ts")
    days = s["ts"].dt.date.unique()
    s = s[s["ts"].dt.date.isin(days[1:3])]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    t = s["ts"] + pd.Timedelta(minutes=30)
    ax.plot(t, s["y30"], color="black", lw=1.5, label="actual")
    ax.plot(t, s["persistence__r30"], lw=1, alpha=0.8, label="persistence")
    ax.plot(t, s[f"{model}__r30"], lw=1.2, label=model)
    ax.axhline(2, color="red", ls=":", lw=1, label="near-empty (2)")
    ax.set_ylabel("Available bikes")
    ax.set_title(f"Station {busy}: 30-minute-ahead predictions ({split})")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_example_station.png", dpi=150)
    plt.close(fig)


def main(split):
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_parquet(WORK / f"preds_{split}.parquet")
    models = model_names(df)
    t = metrics_table(df, models)
    t.to_csv(RESULTS / f"{split}_metrics.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
    if REFERENCE in models:
        s = bootstrap(df, models)
        s.to_csv(RESULTS / f"{split}_significance.csv", index=False, float_format="%.4f")
        print(s.round(4).to_string(index=False))
    plots(df, models, split)
    example_plot(df, split)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "holdout")
