"""Pick the study stations and build station metadata.

160 stations, stratified by location type so the evaluation covers different usage patterns:
  - 60 next to MRT stations (Chinese name contains 捷運 = "MRT")
  - 40 at universities / schools (Chinese name contains a school word, see SCHOOL_WORDS)
  - 60 other (mostly residential / street stations)
Only stations that report regularly in the archive are eligible.
Also computes each station's distance to the nearest MRT-named station and its neighbors
within NEIGHBOR_RADIUS_M (neighbors may be any station, not only study stations).
"""
import glob

import numpy as np
import pandas as pd

from config import RAW_HIST, WORK, NEIGHBOR_RADIUS_M, SEED

# The 2025 archive only has Chinese station names, so location types are matched on Chinese words:
# university, campus, college, senior high, junior high, elementary school, school
SCHOOL_WORDS = ["大學", "校區", "學院", "高中", "國中", "國小", "學校"]


def haversine_matrix(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def main():
    WORK.mkdir(exist_ok=True)
    sites = pd.concat(pd.read_csv(f, dtype={"sno": str}) for f in sorted(glob.glob(str(RAW_HIST / "sites/*.csv"))))
    sites = sites.drop_duplicates("sno", keep="last").reset_index(drop=True)
    sites = sites[sites["act"].astype(str) == "1"].reset_index(drop=True)

    # reporting regularity: average rows per day over a sample of archive days
    sample_days = sorted(glob.glob(str(RAW_HIST / "slots/2025-*.csv")))[::15]
    counts = pd.concat(pd.read_csv(f, dtype={"sno": str}, usecols=["sno"]) for f in sample_days)
    per_day = counts.groupby("sno").size() / len(sample_days)
    sites["rows_per_day"] = sites["sno"].map(per_day).fillna(0)

    name = sites["sna"].str.replace("YouBike2.0_", "", regex=False)
    sites["loc_type"] = "other"
    sites.loc[name.str.contains("|".join(SCHOOL_WORDS)), "loc_type"] = "school"
    sites.loc[name.str.contains("捷運"), "loc_type"] = "mrt"  # 捷運 = MRT

    dist = haversine_matrix(sites["latitude"].to_numpy(), sites["longitude"].to_numpy())
    mrt = sites["loc_type"].eq("mrt").to_numpy()
    sites["dist_mrt_m"] = dist[:, mrt].min(axis=1)
    sites["n_neighbors"] = ((dist > 0) & (dist <= NEIGHBOR_RADIUS_M)).sum(axis=1)

    eligible = sites[(sites["rows_per_day"] >= 60) & (sites["n_neighbors"] >= 1)]
    rng = np.random.default_rng(SEED)
    picks = []
    for t, n in [("mrt", 60), ("school", 40), ("other", 60)]:
        pool = eligible[eligible["loc_type"] == t]
        picks.append(pool.iloc[rng.choice(len(pool), size=min(n, len(pool)), replace=False)])
    study = pd.concat(picks)
    sites["study"] = sites["sno"].isin(study["sno"])

    # neighbor list for every study station (any active station within radius)
    idx = {s: i for i, s in enumerate(sites["sno"])}
    rows = []
    for s in study["sno"]:
        i = idx[s]
        for j in np.where((dist[i] > 0) & (dist[i] <= NEIGHBOR_RADIUS_M))[0]:
            rows.append((s, sites.at[j, "sno"], dist[i, j]))
    pd.DataFrame(rows, columns=["sno", "nbr_sno", "dist_m"]).to_csv(WORK / "neighbors.csv", index=False)

    cols = ["sno", "sna", "sarea", "latitude", "longitude", "loc_type", "dist_mrt_m", "n_neighbors", "rows_per_day", "study"]
    sites[cols].to_csv(WORK / "stations.csv", index=False)
    print(study["loc_type"].value_counts().to_string())
    print(f"{sites['study'].sum()} study stations, {len(rows)} neighbor links")


if __name__ == "__main__":
    main()
