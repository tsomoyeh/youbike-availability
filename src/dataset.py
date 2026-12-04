"""Turn raw station snapshots into a 10-minute grid and model features.

Works on both sources with the same code:
  - the public archive (raw/slots/YYYY-MM-DD.csv, polled every 10 min)
  - my own collection   (data/slots/YYYY-MM-DD.csv, polled every 5 min by collect_youbike.py)

Steps
  1. readings -> wide grid (time x station) of available bikes, using each station's own
     upload time (infoTime); a reading is carried forward at most STALE_MINUTES.
  2. neighbor aggregates for each study station (stations within 500 m).
  3. per-row features at time t, and targets at t+30 and t+60 minutes.
"""
import glob

import numpy as np
import pandas as pd

from config import (EMPTY_THRESHOLD, HOLIDAYS, HORIZONS, STALE_MINUTES, STEP_MIN,
                    WEATHER_CSV, WORK)

STEP = f"{STEP_MIN}min"
STALE_STEPS = STALE_MINUTES // STEP_MIN


# ---------- 1. raw readings -> grid ----------

def load_readings(slot_dir, start, end, keep_sno):
    files = [f for f in sorted(glob.glob(str(slot_dir / "*.csv")))
             if start <= f.split("/")[-1][:10] <= end]
    if not files:
        raise FileNotFoundError(f"no slot files in {slot_dir} between {start} and {end}")
    keep = set(keep_sno)
    parts = []
    for f in files:
        d = pd.read_csv(f, dtype={"sno": str})
        # the live API calls station capacity "Quantity"; the 2025 archive calls it "total"
        if "Quantity" in d and ("total" not in d or d["total"].isna().all()):
            d["total"] = d["Quantity"]
        if "total" not in d:
            d["total"] = np.nan
        if "available_return_bikes" not in d:
            d["available_return_bikes"] = np.nan
        d = d[["sno", "total", "available_rent_bikes", "available_return_bikes", "infoTime"]]
        parts.append(d[d["sno"].isin(keep)])
    r = pd.concat(parts, ignore_index=True)
    r["infoTime"] = pd.to_datetime(r["infoTime"], errors="coerce")
    r = r.dropna(subset=["infoTime"]).drop_duplicates(["sno", "infoTime"])
    return r


def to_grid(readings, start, end):
    """Wide grid of bikes and capacity. Value at grid time g = latest reading with infoTime <= g."""
    r = readings.copy()
    r["slot"] = r["infoTime"].dt.ceil(STEP)
    r = r.sort_values("infoTime").groupby(["slot", "sno"]).last().reset_index()
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta("1D") - pd.Timedelta(STEP), freq=STEP)
    bikes = r.pivot(index="slot", columns="sno", values="available_rent_bikes").reindex(idx)
    observed = bikes.notna()
    bikes = bikes.ffill(limit=STALE_STEPS).astype("float32")
    # steps since the last fresh upload (0 = updated in this slot)
    pos = np.arange(len(idx), dtype="float32")[:, None]
    last_obs = pd.DataFrame(np.where(observed.to_numpy(), pos, np.nan), index=idx, columns=bikes.columns).ffill()
    age = (pos - last_obs).where(bikes.notna())
    cap = r.groupby("sno")["total"].median()
    if cap.isna().any():
        # capacity missing (collected files without it): use the 2025 archive capacity,
        # then bikes + empty docks as a last resort
        saved = WORK / "capacity.parquet"
        if saved.exists():
            cap = cap.fillna(pd.read_parquet(saved)["cap"])
        docks = (r["available_rent_bikes"] + r["available_return_bikes"]).groupby(r["sno"]).median()
        cap = cap.fillna(docks)
    return bikes, age.astype("float32"), cap


# ---------- 2+3. features ----------

def daytype(ts):
    d = pd.DatetimeIndex(ts)
    hol = d.normalize().isin(pd.to_datetime(HOLIDAYS))
    return ((d.dayofweek >= 5) | hol).astype(int)


def build_profile(bikes, study):
    """Historical average bikes and empty-rate per station x daytype x 10-min slot (training data only)."""
    long = bikes[study].stack().rename("bikes").reset_index()
    long.columns = ["ts", "sno", "bikes"]
    long["daytype"] = daytype(long["ts"])
    long["slot"] = long["ts"].dt.hour * 6 + long["ts"].dt.minute // STEP_MIN
    long["empty"] = (long["bikes"] <= EMPTY_THRESHOLD).astype(float)
    prof = long.groupby(["sno", "daytype", "slot"]).agg(prof_bikes=("bikes", "mean"),
                                                        prof_empty=("empty", "mean")).reset_index()
    return prof


def load_weather():
    if not WEATHER_CSV.exists():
        return None
    w = pd.read_csv(WEATHER_CSV, parse_dates=["time"]).set_index("time")
    return w[["precip_mm", "temp_c"]]


def build_features(bikes, age, cap, stations, neighbors, profile, horizons=HORIZONS):
    study = stations.loc[stations["study"], "sno"].tolist()
    study = [s for s in study if s in bikes.columns]
    fill_all = bikes.div(cap.reindex(bikes.columns).clip(lower=1), axis=1)
    empty_all = (bikes <= EMPTY_THRESHOLD).astype("float32").where(bikes.notna())

    meta = stations.set_index("sno")
    loc_code = {"mrt": 0, "school": 1, "other": 2}
    weather = load_weather()
    frames = []
    for s in study:
        nb = [n for n in neighbors.loc[neighbors["sno"] == s, "nbr_sno"] if n in bikes.columns]
        b = bikes[s]
        f = pd.DataFrame(index=bikes.index)
        f["bikes"] = b
        f["cap"] = float(cap.get(s, np.nan))
        f["fill"] = fill_all[s]
        f["age_steps"] = age[s]
        for k in (1, 2, 3, 6):
            f[f"lag{k}"] = b.shift(k)
        f["d10"] = b - b.shift(1)
        f["d30"] = b - b.shift(3)
        f["d60"] = b - b.shift(6)
        f["roll_mean60"] = b.rolling(6, min_periods=1).mean()
        f["roll_std60"] = b.rolling(6, min_periods=2).std()
        if nb:
            nf = fill_all[nb].mean(axis=1)
            f["nbr_fill"] = nf
            f["nbr_d30"] = nf - nf.shift(3)
            f["nbr_empty_frac"] = empty_all[nb].mean(axis=1)
            f["nbr_bikes"] = bikes[nb].sum(axis=1, min_count=1)
        else:
            f["nbr_fill"] = f["nbr_d30"] = f["nbr_empty_frac"] = f["nbr_bikes"] = np.nan
        f["loc_type"] = loc_code[meta.at[s, "loc_type"]]
        f["dist_mrt_m"] = meta.at[s, "dist_mrt_m"]
        f["n_neighbors"] = len(nb)
        f["lat"] = meta.at[s, "latitude"]
        f["lon"] = meta.at[s, "longitude"]
        for name, h in horizons.items():
            f[f"y{name}"] = b.shift(-h)
        f["sno"] = s
        frames.append(f.reset_index(names="ts"))

    df = pd.concat(frames, ignore_index=True)
    df["sno"] = df["sno"].astype(str)
    mod = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df["tod_sin"] = np.sin(2 * np.pi * mod / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * mod / 1440)
    df["hour"] = df["ts"].dt.hour
    df["dow"] = df["ts"].dt.dayofweek
    df["daytype"] = daytype(df["ts"])

    # historical profile at the target time for each horizon (and at the current time)
    p = profile.set_index(["sno", "daytype", "slot"])
    for name, h in {"now": 0, **horizons}.items():
        tt = df["ts"] + pd.Timedelta(minutes=STEP_MIN * h)
        key = pd.MultiIndex.from_arrays([df["sno"], daytype(tt), tt.dt.hour * 6 + tt.dt.minute // STEP_MIN])
        vals = p.reindex(key)
        df[f"prof_bikes_{name}"] = vals["prof_bikes"].to_numpy()
        df[f"prof_empty_{name}"] = vals["prof_empty"].to_numpy()

    if weather is not None:
        w = weather.reindex(pd.date_range(df["ts"].min().floor("h"), df["ts"].max().ceil("h"), freq="h")).ffill()
        key = df["ts"].dt.floor("h")
        df["precip_mm"] = w["precip_mm"].reindex(key).to_numpy()
        df["temp_c"] = w["temp_c"].reindex(key).to_numpy()
        df["rain_3h"] = w["precip_mm"].rolling(3, min_periods=1).sum().reindex(key).to_numpy()

    df = df[df["bikes"].notna()]
    for name in horizons:
        df[f"empty{name}"] = (df[f"y{name}"] <= EMPTY_THRESHOLD).astype("float32").where(df[f"y{name}"].notna())
    return df.reset_index(drop=True)


def relevant_stations():
    stations = pd.read_csv(WORK / "stations.csv", dtype={"sno": str})
    neighbors = pd.read_csv(WORK / "neighbors.csv", dtype={"sno": str, "nbr_sno": str})
    keep = set(stations.loc[stations["study"], "sno"]) | set(neighbors["nbr_sno"])
    return stations, neighbors, keep
