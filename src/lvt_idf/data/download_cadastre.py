"""Download Etalab Cadastre parcelles for Île-de-France and compute Lambert-93 geometry metrics.

Outputs:
- `data/interim/cadastre_idf_parcelles.parquet`: parcel-level metrics (centroid in EPSG:2154 &
  WGS84, official contenance, polygon area, perimeter, Polsby-Popper compactness, distance to CBD).
- `data/interim/cadastre_idf_sections.parquet`: section-level centroid fallback for historical
  parcels subdivided/remapped since 2014.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
from pyproj import Transformer

from lvt_idf.config import ProjectConfig
from lvt_idf.data.download_dvf import download_file

logger = logging.getLogger(__name__)


def compute_cbd_l93(cfg: ProjectConfig) -> tuple[float, float]:
    """Return CBD reference coordinates (Notre-Dame / Châtelet) in Lambert-93 meters."""
    lon, lat = cfg.cbd_lon_lat
    transformer = Transformer.from_crs(cfg.crs_wgs84, cfg.crs_metric, always_xy=True)
    x_cbd, y_cbd = transformer.transform(lon, lat)
    return float(x_cbd), float(y_cbd)


def process_department_cadastre(
    dep: str,
    gz_path: Path,
    cfg: ProjectConfig,
    cbd_xy: tuple[float, float],
) -> pl.DataFrame:
    """Read a departmental Etalab cadastre GeoJSON.gz and extract tabular geometry metrics."""
    logger.info("Reading cadastre polygons for dep %s (%s)...", dep, gz_path.name)
    gdf = gpd.read_file(
        f"/vsigzip/{gz_path.resolve()}",
        columns=["id", "commune", "prefixe", "section", "contenance", "arpente"],
    )
    if gdf.crs is None:
        gdf = gdf.set_crs(cfg.crs_wgs84)

    # Project to metric Lambert-93 (EPSG:2154)
    gdf_l93 = gdf.to_crs(cfg.crs_metric)
    centroids_l93 = gdf_l93.geometry.centroid
    x_l93 = centroids_l93.x.to_numpy(dtype=np.float64)
    y_l93 = centroids_l93.y.to_numpy(dtype=np.float64)

    area_geom = gdf_l93.geometry.area.to_numpy(dtype=np.float64)
    perim = gdf_l93.geometry.length.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        compacite = np.where(perim > 0, (4.0 * math.pi * area_geom) / (perim**2), np.nan)
    compacite = np.clip(compacite, 0.0, 1.0)

    # Transform centroids back to WGS84 (faster than computing WGS84 centroids directly)
    inv_tr = Transformer.from_crs(cfg.crs_metric, cfg.crs_wgs84, always_xy=True)
    lon, lat = inv_tr.transform(x_l93, y_l93)

    dist_cbd_km = np.hypot(x_l93 - cbd_xy[0], y_l93 - cbd_xy[1]) / 1000.0

    id_parcelle = gdf["id"].astype(str).to_list()
    commune = gdf["commune"].astype(str).to_list()
    prefixe = gdf["prefixe"].fillna("000").astype(str).str.zfill(3).to_list()
    section = gdf["section"].fillna("").astype(str).str.upper().str.zfill(2).to_list()
    id_section = [f"{c}{p}{s}" for c, p, s in zip(commune, prefixe, section)]

    contenance = pl.Series(
        "surface_cadastrale",
        gdf["contenance"].to_numpy(dtype=np.float64, na_value=np.nan),
        dtype=pl.Float64,
    ).fill_nan(None)

    df = pl.DataFrame(
        {
            "id_parcelle": pl.Series(id_parcelle, dtype=pl.Utf8),
            "id_section": pl.Series(id_section, dtype=pl.Utf8),
            "code_departement": pl.Series([dep] * len(id_parcelle), dtype=pl.Utf8),
            "code_commune": pl.Series(commune, dtype=pl.Utf8),
            "surface_cadastrale": contenance,
            "area_geom_m2": pl.Series(area_geom, dtype=pl.Float64),
            "perimetre_m": pl.Series(perim, dtype=pl.Float64),
            "compacite": pl.Series(compacite, dtype=pl.Float64),
            "x_l93": pl.Series(x_l93, dtype=pl.Float64),
            "y_l93": pl.Series(y_l93, dtype=pl.Float64),
            "lon": pl.Series(lon, dtype=pl.Float64),
            "lat": pl.Series(lat, dtype=pl.Float64),
            "dist_cbd_km": pl.Series(dist_cbd_km, dtype=pl.Float64),
        }
    )
    # Ensure uniqueness on id_parcelle (rare duplicates in raw cadastre)
    df = df.unique(subset=["id_parcelle"], keep="first")
    logger.info("Dep %s cadastre processed: %s parcels", dep, f"{df.height:,}")
    return df


def ingest_cadastre_idf(
    cfg: ProjectConfig,
    force: bool = False,
    keep_raw_files: bool = False,
) -> tuple[Path, Path]:
    """Download and build consolidated IDF parcel & section tables in Lambert-93."""
    interim_dir = cfg.path("interim")
    parcelles_out = interim_dir / "cadastre_idf_parcelles.parquet"
    sections_out = interim_dir / "cadastre_idf_sections.parquet"

    if parcelles_out.exists() and sections_out.exists() and not force:
        logger.info("Skipping cadastre ingestion (already exists: %s)", parcelles_out)
        return parcelles_out, sections_out

    raw_dir = cfg.path("raw_cadastre")
    cbd_xy = compute_cbd_l93(cfg)
    dfs: list[pl.DataFrame] = []

    for dep in cfg.departments:
        dep_parquet = interim_dir / f"cadastre_dep_{dep}.parquet"
        if dep_parquet.exists() and not force:
            dfs.append(pl.read_parquet(dep_parquet))
            continue

        url = cfg.cadastre_url_template.format(dep=dep)
        gz_path = raw_dir / f"cadastre-{dep}-parcelles.json.gz"
        download_file(url, gz_path)
        df_dep = process_department_cadastre(dep, gz_path, cfg, cbd_xy)
        df_dep.write_parquet(dep_parquet, compression="zstd")
        dfs.append(df_dep)
        if not keep_raw_files and gz_path.exists():
            gz_path.unlink()

    df_all = pl.concat(dfs, how="vertical")
    df_all.write_parquet(parcelles_out, compression="zstd")

    # Section-level fallback centroids (mean Lambert-93 coordinates of parcels in the section)
    df_sections = (
        df_all.group_by(["id_section", "code_departement", "code_commune"])
        .agg(
            pl.col("x_l93").mean().alias("sec_x_l93"),
            pl.col("y_l93").mean().alias("sec_y_l93"),
            pl.col("lon").mean().alias("sec_lon"),
            pl.col("lat").mean().alias("sec_lat"),
            pl.col("dist_cbd_km").mean().alias("sec_dist_cbd_km"),
            pl.len().alias("sec_n_parcelles"),
        )
    )
    df_sections.write_parquet(sections_out, compression="zstd")
    logger.info(
        "Consolidated IDF cadastre saved: %s parcels, %s sections",
        f"{df_all.height:,}",
        f"{df_sections.height:,}",
    )
    return parcelles_out, sections_out
