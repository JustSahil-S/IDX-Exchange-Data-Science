"""Build df_v2 from notebook 04 and write processed CSV. Run from repo root."""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

DATA_DIR = Path(os.getenv("IDX_DATA_DIR", "data"))
OUT_PATH = DATA_DIR / "processed/sales_preprocessed_feature_engineered.csv"
REFERENCE_YEAR = 2025
SMOOTH_K = 20
K_NEIGHBORS = 10
EARTH_RADIUS_KM = 6371


def oof_target_encode(keys, target, is_train, n_splits=5):
    keys = keys.astype("string").fillna("__missing__")
    out = pd.Series(np.nan, index=keys.index)
    train_rows = np.where(is_train)[0]
    test_rows = np.where(~is_train)[0]

    def fit_apply(fit_rows, apply_rows):
        y = target.iloc[fit_rows]
        prior = y.mean()
        stats = y.groupby(keys.iloc[fit_rows]).agg(["mean", "count"])
        encoded_mean = (stats["count"] * stats["mean"] + SMOOTH_K * prior) / (
            stats["count"] + SMOOTH_K
        )
        return keys.iloc[apply_rows].map(encoded_mean).fillna(prior).values

    for fit, held in KFold(n_splits, shuffle=True, random_state=0).split(train_rows):
        out.iloc[train_rows[held]] = fit_apply(train_rows[fit], train_rows[held])
    out.iloc[test_rows] = fit_apply(train_rows, test_rows)
    return out


def main() -> None:
    df_te = pd.read_csv(DATA_DIR / "processed/sales_preprocessed_1_target_encoded.csv")

    baths = df_te["BathroomsTotalInteger"].replace(0, np.nan)
    df_te["BedBathRatio"] = df_te["BedroomsTotal"] / baths
    df_te["BedBathRatio"] = df_te["BedBathRatio"].fillna(df_te["BedBathRatio"].median())

    year_built = df_te["YearBuilt"].where(df_te["YearBuilt_missing"] == 0)
    df_te["PropertyAge"] = (REFERENCE_YEAR - year_built).clip(lower=0)
    df_te["PropertyAge"] = df_te["PropertyAge"].fillna(df_te["PropertyAge"].median())

    os.environ["SHAPE_RESTORE_SHX"] = "YES"
    districts = pd.read_csv(
        DATA_DIR / "raw/csv/California_School_District_Areas_2024-25.csv",
        usecols=["CDCode", "DistrictName", "DistrictType"],
    )
    shapes = gpd.read_file(DATA_DIR / "raw/csv/DistrictAreas2425.shp")
    districts = gpd.GeoDataFrame(
        districts,
        geometry=shapes.geometry.make_valid().values,
        crs="EPSG:3857",
    )

    points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(df_te["Longitude"], df_te["Latitude"]),
        index=df_te.index,
        crs="EPSG:4326",
    ).to_crs(districts.crs)

    district_levels = {
        "SecondaryDistrict": ["High", "Unified"],
        "ElementaryDistrict": ["Elementary", "Unified"],
    }
    train_mask = df_te["split"] == "train"
    global_mean = df_te.loc[train_mask, "ClosePrice"].mean()

    district_keys = {}
    for col, types in district_levels.items():
        matches = gpd.sjoin(
            points,
            districts[districts["DistrictType"].isin(types)],
            how="left",
            predicate="within",
        )
        matches["type_rank"] = matches["DistrictType"].map({t: i for i, t in enumerate(types)})
        matches = matches.sort_values("type_rank", kind="stable")
        matches = matches[~matches.index.duplicated(keep="first")].sort_index()
        district_keys[col] = matches["CDCode"]

        keys = matches["CDCode"].astype("string").fillna("__missing__")
        df_te[f"{col}_missing"] = matches["CDCode"].isna().astype("int8")
        stats = df_te.loc[train_mask].groupby(keys[train_mask])["ClosePrice"].agg(["mean", "count"])
        encoded_mean = (stats["count"] * stats["mean"] + SMOOTH_K * global_mean) / (
            stats["count"] + SMOOTH_K
        )
        df_te[f"{col}_te"] = keys.map(encoded_mean).fillna(global_mean)

    df_v2 = df_te.copy()
    is_train = (df_v2["split"] == "train").values
    price = df_v2["ClosePrice"]
    price_per_sqft = (price / df_v2["LivingArea"]).where(df_v2["LivingArea"] > 0)

    category_keys = {col: df_te[f"{col}_te"] for col in ["City", "PostalCode", "HighSchoolDistrict"]}
    category_keys.update(district_keys)

    for col, keys in category_keys.items():
        df_v2[f"{col}_te"] = oof_target_encode(keys, price, is_train)
        df_v2[f"{col}_ppsf_te"] = oof_target_encode(keys, price_per_sqft, is_train)

    valid_coords = (
        df_v2["Latitude"].between(32, 42.1) & df_v2["Longitude"].between(-124.5, -114)
    ).values
    coords = np.radians(df_v2[["Latitude", "Longitude"]].values)
    train_rows = np.where(is_train & valid_coords)[0]
    query_rows = np.where(valid_coords)[0]

    tree = BallTree(coords[train_rows], metric="haversine")
    dist, ind = tree.query(coords[query_rows], k=K_NEIGHBORS + 1)

    self_match = train_rows[ind] == query_rows[:, None]
    keep = ~self_match
    keep[~self_match.any(axis=1), K_NEIGHBORS] = False
    ind = ind[keep].reshape(-1, K_NEIGHBORS)
    dist = dist[keep].reshape(-1, K_NEIGHBORS)

    nbr_log_price = np.log(price.values[train_rows])[ind]
    nbr_ppsf = price_per_sqft.values[train_rows][ind]

    nbr = pd.DataFrame(
        index=df_v2.index,
        columns=["NbrLogPrice", "NbrPricePerSqft", "NbrDistKm"],
        dtype=float,
    )
    nbr.iloc[query_rows, 0] = np.median(nbr_log_price, axis=1)
    nbr.iloc[query_rows, 1] = np.nanmedian(nbr_ppsf, axis=1)
    nbr.iloc[query_rows, 2] = dist[:, -1] * EARTH_RADIUS_KM
    nbr = nbr.fillna(nbr[is_train].median())
    df_v2[nbr.columns] = nbr

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_v2.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} shape={df_v2.shape}")


if __name__ == "__main__":
    main()
