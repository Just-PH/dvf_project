"""Build the enriched Île-de-France analytical panel (DVF + Cadastre + BDNB + DPE + PLU + IDFM + Filosofi + BT01).

Assigns deterministic 5 km Lambert-93 spatial blocks (`cv_fold` in 0..4) stratified by ring so
all Phase 1+ econometric models evaluate strictly out-of-sample in space (zero spatial leakage).
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)


def _compute_rail_features(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    gares: pl.DataFrame,
) -> dict[str, np.ndarray]:
    """Compute exact Lambert-93 distances to Metro, RER/Train, Tramway, and station density within 1 km."""
    valid = np.isfinite(x_l93) & np.isfinite(y_l93)
    pts = np.column_stack([x_l93[valid], y_l93[valid]])
    n = len(x_l93)

    def _nearest_dist(sub: pl.DataFrame) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        if sub.is_empty() or not valid.any():
            return out
        tree = cKDTree(np.column_stack([sub["x_l93"].to_numpy(), sub["y_l93"].to_numpy()]))
        d, _ = tree.query(pts, k=1, workers=-1)
        out[valid] = d
        return out

    metro = gares.filter(pl.col("is_metro"))
    rer_train = gares.filter(pl.col("is_rer_train"))
    tram = gares.filter(pl.col("is_tram"))
    rail_heavy = gares.filter(pl.col("is_metro") | pl.col("is_rer_train"))

    d_metro = _nearest_dist(metro)
    d_rer = _nearest_dist(rer_train)
    d_tram = _nearest_dist(tram)
    d_heavy = _nearest_dist(rail_heavy)

    # Count distinct heavy rail stations (Metro + RER + Train) within 1 km
    n_rail_1km = np.zeros(n, dtype=np.int32)
    if not rail_heavy.is_empty() and valid.any():
        # Deduplicate station hubs at identical coordinates
        hubs = rail_heavy.unique(subset=["nom_gares"])
        tree_hub = cKDTree(np.column_stack([hubs["x_l93"].to_numpy(), hubs["y_l93"].to_numpy()]))
        counts = tree_hub.query_ball_point(pts, r=1000.0, return_length=True, workers=-1)
        n_rail_1km[valid] = counts

    return {
        "dist_metro_m": d_metro,
        "dist_rer_train_m": d_rer,
        "dist_tram_m": d_tram,
        "dist_rail_heavy_m": d_heavy,
        "n_rail_1km": n_rail_1km,
    }


def _attach_filosofi_200m(df: pl.DataFrame, filo: pl.DataFrame) -> pl.DataFrame:
    """Attach nearest Filosofi 200 m cell within 400 m (Lambert-93)."""
    x = df["x_l93"].to_numpy()
    y = df["y_l93"].to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)

    tree = cKDTree(np.column_stack([filo["filo_x_l93"].to_numpy(), filo["filo_y_l93"].to_numpy()]))
    dists, idx = tree.query(np.column_stack([x[valid], y[valid]]), k=1, workers=-1)

    n = df.height
    matched_idx = np.full(n, -1, dtype=np.int64)
    ok = dists <= 400.0
    valid_pos = np.flatnonzero(valid)
    matched_idx[valid_pos[ok]] = idx[ok]

    filo_cols = [
        "filo_pop_dens_km2",
        "filo_rev_moy_ind",
        "filo_part_pauv",
        "filo_part_prop",
        "filo_part_mais",
        "filo_part_log_soc",
        "filo_surf_moy_men",
    ]
    new_cols = []
    has_match = matched_idx >= 0
    for c in filo_cols:
        src = filo[c].to_numpy()
        arr = np.full(n, np.nan, dtype=np.float64)
        arr[has_match] = src[matched_idx[has_match]]
        new_cols.append(pl.Series(c, arr, dtype=pl.Float64).fill_nan(None))

    return df.with_columns(new_cols)


def _attach_gpu_plu(df: pl.DataFrame, gpu_path: Path, crs_metric: str) -> pl.DataFrame:
    """Spatial point-in-polygon join of unique transaction coordinates to GPU PLU `zone_urba`."""
    logger.info("Joining unique geolocated coordinates to GPU PLU zones...")
    zones = gpd.read_parquet(gpu_path)[["plu_typezone", "plu_libelle", "geometry"]]
    zones = zones[zones.geometry.notnull()].copy()

    # Join on unique (id_parcelle) or unique rounded coordinates to avoid redundant point-in-polygon work
    uniq_pts = (
        df.filter(pl.col("x_l93").is_not_null() & pl.col("y_l93").is_not_null())
        .with_columns(
            pl.col("x_l93").round(1).alias("_xr"),
            pl.col("y_l93").round(1).alias("_yr"),
        )
        .select("_xr", "_yr")
        .unique()
    )
    logger.info("Running sjoin on %s unique geolocated points vs %s PLU zones...", f"{uniq_pts.height:,}", f"{len(zones):,}")

    pts_gdf = gpd.GeoDataFrame(
        {"_xr": uniq_pts["_xr"].to_numpy(), "_yr": uniq_pts["_yr"].to_numpy()},
        geometry=gpd.points_from_xy(uniq_pts["_xr"].to_numpy(), uniq_pts["_yr"].to_numpy()),
        crs=crs_metric,
    )
    joined = gpd.sjoin(pts_gdf, zones, how="left", predicate="within")

    # Priority if overlapping PLU polygons exist: U > AUc > AUs > N > A
    priority = {"U": 1, "AUc": 2, "AUs": 3, "N": 4, "A": 5}
    joined["_prio"] = joined["plu_typezone"].map(priority).fillna(9)
    joined = joined.sort_values("_prio").drop_duplicates(subset=["_xr", "_yr"], keep="first")

    plu_lookup = pl.DataFrame(
        {
            "_xr": pl.Series(joined["_xr"].to_numpy(), dtype=pl.Float64),
            "_yr": pl.Series(joined["_yr"].to_numpy(), dtype=pl.Float64),
            "plu_typezone": pl.Series(joined["plu_typezone"].astype(object).where(joined["plu_typezone"].notna(), None).tolist(), dtype=pl.Utf8),
            "plu_libelle": pl.Series(joined["plu_libelle"].astype(object).where(joined["plu_libelle"].notna(), None).tolist(), dtype=pl.Utf8),
        }
    )

    out = (
        df.with_columns(
            pl.col("x_l93").round(1).alias("_xr"),
            pl.col("y_l93").round(1).alias("_yr"),
        )
        .join(plu_lookup, on=["_xr", "_yr"], how="left")
        .drop(["_xr", "_yr"])
    )
    match_pct = 100.0 * float(out.select(pl.col("plu_typezone").is_not_null().mean()).item())
    logger.info("GPU PLU zoning matched on %.1f%% of IDF mutations", match_pct)
    return out


def _assign_spatial_cv_blocks(df: pl.DataFrame, block_size_m: int = 5000, n_folds: int = 5) -> pl.DataFrame:
    """Assign deterministic 5 km spatial blocks stratified by ring (zero spatial leakage)."""
    df = df.with_columns(
        (
            (pl.col("x_l93") // block_size_m).cast(pl.Int64).cast(pl.Utf8)
            + "_"
            + (pl.col("y_l93") // block_size_m).cast(pl.Int64).cast(pl.Utf8)
        ).alias("block_5km_id")
    )

    blocks = (
        df.filter(pl.col("block_5km_id").is_not_null())
        .group_by("block_5km_id")
        .agg(
            pl.col("couronne").mode().first().alias("_ring"),
            pl.len().alias("_n"),
        )
        .sort(["_ring", "_n", "block_5km_id"], descending=[False, True, False])
    )
    # Snake-order assignment across folds within each ring balances fold sizes and rings
    folds = []
    for i in range(blocks.height):
        cycle = i // n_folds
        pos = i % n_folds
        folds.append(pos if cycle % 2 == 0 else (n_folds - 1 - pos))
    block_map = blocks.select("block_5km_id").with_columns(
        pl.Series("cv_fold", folds, dtype=pl.Int8)
    )
    return df.join(block_map, on="block_5km_id", how="left")


def build_enriched_panel(cfg: ProjectConfig) -> Path:
    """Join clean DVF mutations with BDNB, BT01/ICC, IDFM rail, Filosofi 200m, and GPU PLU."""
    interim = cfg.path("interim")
    processed = cfg.path("processed")

    df = pl.read_parquet(processed / "dvf_idf_mutations.parquet").with_columns(
        pl.col("date_mutation").dt.month().alias("mois")
    )

    # 1. Join INSEE BT01 & ICC construction costs
    costs = pl.read_parquet(interim / "insee_construction_costs.parquet")
    df = df.join(
        costs.select("annee", "mois", "bt01", "icc", "bt01_idx_2020", "icc_idx_2020"),
        on=["annee", "mois"],
        how="left",
    )

    # 2. Join BDNB parcel-level attributes
    bdnb = pl.read_parquet(interim / "bdnb_idf_parcelles.parquet")
    df = df.join(bdnb, on="id_parcelle", how="left")

    # Compute building age at time of sale (capped sensibly for anomalies)
    df = df.with_columns(
        pl.when(
            pl.col("annee_construction_best").is_not_null()
            & (pl.col("annee_construction_best") >= 1700)
            & (pl.col("annee_construction_best") <= pl.col("annee") + 2)
        )
        .then((pl.col("annee") - pl.col("annee_construction_best")).clip(lower_bound=0.0))
        .otherwise(None)
        .alias("age_bati_vente"),
        # Clean DPE energy letter (A..G only)
        pl.when(pl.col("dpe_classe_energie").is_in(["A", "B", "C", "D", "E", "F", "G"]))
        .then(pl.col("dpe_classe_energie"))
        .otherwise(None)
        .alias("dpe_classe_clean"),
    )

    # 3. Join IDFM rail accessibility
    gares = pl.read_parquet(interim / "idfm_gares.parquet")
    rail = _compute_rail_features(df["x_l93"].to_numpy(), df["y_l93"].to_numpy(), gares)
    df = df.with_columns(
        pl.Series("dist_metro_m", rail["dist_metro_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("dist_rer_train_m", rail["dist_rer_train_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("dist_tram_m", rail["dist_tram_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("dist_rail_heavy_m", rail["dist_rail_heavy_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("n_rail_1km", rail["n_rail_1km"], dtype=pl.Int32),
    )

    # 4. Join Filosofi 200 m socioeconomic grid
    filo = pl.read_parquet(interim / "filosofi_idf_200m.parquet")
    df = _attach_filosofi_200m(df, filo)

    # 5. Join GPU PLU zoning
    gpu_path = interim / "gpu_idf_zone_urba.parquet"
    if gpu_path.exists():
        df = _attach_gpu_plu(df, gpu_path, cfg.crs_metric)

    # 6. Assign 5 km spatial CV blocks
    df = _assign_spatial_cv_blocks(df, block_size_m=5000, n_folds=5)

    out_path = processed / "panel_idf_enriched.parquet"
    df.write_parquet(out_path, compression="zstd")
    logger.info(
        "Saved enriched IDF analytical panel: %s rows, %d cols -> %s (%.1f MB)",
        f"{df.height:,}",
        df.width,
        out_path,
        out_path.stat().st_size / 1e6,
    )
    return out_path
