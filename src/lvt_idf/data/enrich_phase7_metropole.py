"""Phase 7 Data Enrichment: Full Core Metropolis (75, 92, 93, 94 — 124 communes + 20 Paris arr.).

Downloads and caches:
1. Official 2025 Strategic Road Ambient Noise Lden (5 dB bands) for 92, 93, 94 (reusing cached 75)
   via parallel tiled WFS requests to `ogc.geo-ide.developpement-durable.gouv.fr`.
2. Unified micro-spatial feature cache for all ~187,000 unique residential parcels in 75, 92, 93, 94:
   - `noise_lden_db` (exact street-level road noise exposure, 12 m facade buffer, 50 dB quiet floor)
   - `open_space_50m`, `open_space_100m`, `nbr_height_max_50m`, `nbr_height_mean_50m`, `nbr_n_buildings_50m`
   - `transit_best_cbd_min`, `peak_rail_freq_1km` (IDFM GTFS)
   - `dist_highway_m`, `dist_river_m`, `in_peb_major_airport` (IGN & DGAC PEB)
"""

from __future__ import annotations

import logging
import ssl
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import polars as pl
from shapely.geometry import Point

from lvt_idf.data.enrich_phase5 import (
    build_env_noise_idf,
    build_idfm_transit_times,
    compute_parcel_env_features,
    compute_parcel_transit_features,
)
from lvt_idf.data.enrich_phase6 import (
    _fix_wfs11_latlon_swap,
    _parse_db_value,
    compute_micro_open_space_features,
)

logger = logging.getLogger(__name__)

# Department WGS84 bounding boxes (min_lat, min_lon, max_lat, max_lon) with small buffer
DEP_BBOX_WGS84 = {
    "92": (48.725, 2.140, 48.952, 2.342),
    "93": (48.815, 2.282, 48.992, 2.605),
    "94": (48.680, 2.302, 48.868, 2.605),
}


def _fetch_single_tile(wfs_base: str, typename: str, bbox: str) -> gpd.GeoDataFrame | None:
    ctx = ssl.create_default_context()
    url = (
        f"{wfs_base}&SERVICE=WFS&VERSION=1.1.0&REQUEST=GetFeature"
        f"&TYPENAME={typename}&BBOX={bbox}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            raw = resp.read()
        if len(raw) < 350:
            return None
        with tempfile.NamedTemporaryFile(suffix=".gml") as tf:
            tf.write(raw)
            tf.flush()
            g = gpd.read_file(tf.name)
        if len(g) == 0:
            return None
        g.columns = [c.lower() if c != g.geometry.name else c for c in g.columns]
        g = _fix_wfs11_latlon_swap(g).to_crs("EPSG:2154")
        g["db_val"] = [_parse_db_value(v) for v in g["legende"]]
        return g.dropna(subset=["db_val"])[["db_val", "geometry"]]
    except (OSError, ValueError) as e:
        logger.warning("WFS tile %s (%s) failed: %s", typename, bbox, e)
        return None


def fetch_dep_noise_lden(
    dep: str,
    cfg_raw: dict[str, Any],
    interim_dir: Path,
    force: bool = False,
) -> gpd.GeoDataFrame:
    """Download & cache official 2025 Strategic Road Noise Lden polygons for dep in {75, 92, 93, 94}."""
    if dep == "75":
        p75 = interim_dir / "paris_noise_lden.parquet"
        if p75.exists():
            logger.info("Using cached dep 75 Lden noise: %s", p75)
            return gpd.read_parquet(p75)[["db_val", "geometry"]]

    out_path = interim_dir / f"dep{dep}_noise_lden.parquet"
    if out_path.exists() and not force:
        logger.info("Using cached dep %s Lden noise: %s", dep, out_path)
        return gpd.read_parquet(out_path)

    wfs_base = cfg_raw["enrichment"][f"dep{dep}_noise_wfs_url"]
    typename = f"ms:N_BRUIT_ZBR_INFRA_R_A_LD_S_0{dep}"
    min_lat, min_lon, max_lat, max_lon = DEP_BBOX_WGS84[dep]

    # 4x4 grid = 16 tiles, fetched 4 in parallel
    lats = np.linspace(min_lat, max_lat, 5)
    lons = np.linspace(min_lon, max_lon, 5)
    bboxes = [
        f"{lats[i]:.5f},{lons[j]:.5f},{lats[i + 1]:.5f},{lons[j + 1]:.5f},EPSG:4326"
        for i in range(4)
        for j in range(4)
    ]

    logger.info("Downloading official 2025 Lden road noise WFS for dep %s (16 tiles, 4 threads)...", dep)
    parts: list[gpd.GeoDataFrame] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_single_tile, wfs_base, typename, bb) for bb in bboxes]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None and len(res) > 0:
                parts.append(res)

    if not parts:
        raise RuntimeError(f"No noise polygons downloaded for dep {dep}")

    full = gpd.GeoDataFrame(gpd.pd.concat(parts, ignore_index=True), crs="EPSG:2154")
    full = full.drop_duplicates(subset=["db_val", "geometry"]).reset_index(drop=True)
    full.to_parquet(out_path, compression="zstd")
    logger.info("Saved %d Lden noise polygons for dep %s -> %s", len(full), dep, out_path)
    return full


def _attach_dep_noise_to_points(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    noise_gdf: gpd.GeoDataFrame,
) -> np.ndarray:
    """Assign max road noise Lden (dB) within 12 m facade buffer of each parcel centroid (quiet floor = 50 dB)."""
    n = len(x_l93)
    out = np.full(n, 50.0, dtype=np.float64)
    if len(noise_gdf) == 0 or n == 0:
        return out
    pts = gpd.GeoDataFrame(
        {"_idx": np.arange(n)},
        geometry=[Point(xi, yi).buffer(12.0) for xi, yi in zip(x_l93, y_l93, strict=False)],
        crs="EPSG:2154",
    )
    joined = gpd.sjoin(pts, noise_gdf[["db_val", "geometry"]], how="inner", predicate="intersects")
    if len(joined) > 0:
        mx = joined.groupby("_idx")["db_val"].max()
        out[mx.index.to_numpy()] = mx.to_numpy()
    return out


def build_metropole_parcel_micro_features(
    panel: pl.DataFrame,
    cfg_raw: dict[str, Any],
    root: Path,
    force: bool = False,
) -> pl.DataFrame:
    """Build & cache complete micro-spatial features for ALL ~187k residential parcels in 75, 92, 93, 94."""
    interim = root / cfg_raw["paths"]["interim"]
    out_path = interim / "metropole_75_92_93_94_parcel_micro.parquet"
    if out_path.exists() and not force:
        logger.info("Using cached Core Metropolis parcel micro-features: %s", out_path)
        return pl.read_parquet(out_path)

    # Unique residential parcels across 75, 92, 93, 94
    parcels = (
        panel.filter(
            pl.col("code_departement").is_in(["75", "92", "93", "94"])
            & pl.col("segment").is_in(["appartement_simple", "maison_simple"])
            & pl.col("x_l93").is_not_null()
        )
        .select(["id_parcelle", "code_departement", "x_l93", "y_l93"])
        .unique(subset=["id_parcelle"], keep="first")
        .sort(["code_departement", "id_parcelle"])
    )
    logger.info("Building Core Metropolis micro-features for %d unique parcels (75, 92, 93, 94)...", parcels.height)

    # 1. Official 2025 Road Noise Lden per department
    noise_arr = np.full(parcels.height, 50.0, dtype=np.float64)
    deps_arr = parcels["code_departement"].to_numpy()
    px = parcels["x_l93"].to_numpy()
    py = parcels["y_l93"].to_numpy()

    for dep in ["75", "92", "93", "94"]:
        ngdf = fetch_dep_noise_lden(dep, cfg_raw, interim, force=force)
        m = deps_arr == dep
        logger.info("Joining official Lden noise to %d parcels in dep %s...", int(m.sum()), dep)
        noise_arr[m] = _attach_dep_noise_to_points(px[m], py[m], ngdf)

    # 2. Exact 50 m & 100 m "vide autour" & neighbor heights from full IDF BDNB stock
    open_feats = compute_micro_open_space_features(
        px,
        py,
        bdnb_path=interim / "bdnb_idf_parcelles.parquet",
        cadastre_path=interim / "cadastre_idf_parcelles.parquet",
        target_parcel_ids=parcels["id_parcelle"].to_numpy(),
    )

    # 3. IDFM GTFS transit times + IGN highways/rivers + DGAC PEB
    stations_df = build_idfm_transit_times(cfg_raw, root)
    peb_gdf, hw_pts, riv_pts = build_env_noise_idf(cfg_raw, root)
    tr_feats = compute_parcel_transit_features(px, py, stations_df)
    env_feats = compute_parcel_env_features(px, py, peb_gdf, hw_pts, riv_pts)

    out_df = parcels.select(["id_parcelle", "code_departement"]).with_columns(
        pl.Series("noise_lden_db", noise_arr),
        *[pl.Series(k, v) for d in (open_feats, tr_feats, env_feats) for k, v in d.items()],
    )
    out_df.write_parquet(out_path, compression="zstd")
    logger.info("Saved Core Metropolis parcel micro-features (%d parcels) -> %s", out_df.height, out_path)
    return out_df
