"""Ingest contextual & macroeconomic open datasets for Île-de-France:

1. INSEE construction cost indices: BT01 (monthly, 2014-2026) and ICC (quarterly, 2013-2026).
2. Île-de-France Mobilités (IDFM) rail stations (Metro, RER, Train, Tramway) in Lambert-93.
3. INSEE Filosofi 2019 200 m socioeconomic grid (population density, income, housing mix).
4. Géoportail de l'Urbanisme (GPU) PLU zoning (`wfs_du:zone_urba`) via tiled WFS in Lambert-93.
"""

from __future__ import annotations

import logging
import re
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import requests
from pyproj import Transformer
from shapely.geometry import shape

from lvt_idf.config import ProjectConfig
from lvt_idf.data.download_dvf import download_file

logger = logging.getLogger(__name__)


def ingest_insee_construction_costs(cfg: ProjectConfig, force: bool = False) -> Path:
    """Fetch official INSEE BT01 (monthly) and ICC (quarterly) series via BDM SDMX."""
    out_path = cfg.path("interim") / "insee_construction_costs.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping INSEE construction costs (already exists: %s)", out_path)
        return out_path

    def _fetch_sdmx(url: str) -> list[tuple[str, float]]:
        r = requests.get(url, timeout=30, headers={"User-Agent": "lvt-idf/0.1"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
        obs = []
        for el in root.iter():
            if el.tag.endswith("Obs"):
                tp = el.attrib.get("TIME_PERIOD")
                val = el.attrib.get("OBS_VALUE")
                if tp and val:
                    obs.append((tp, float(val)))
        return obs

    bt01_obs = _fetch_sdmx(cfg.raw["enrichment"]["insee_bt01_url"])
    icc_obs = _fetch_sdmx(cfg.raw["enrichment"]["insee_icc_url"])

    # Build quarterly ICC map (year, quarter) -> icc
    icc_rows = []
    for tp, val in icc_obs:
        m = re.match(r"^(\d{4})-Q([1-4])$", tp)
        if m:
            icc_rows.append({"annee": int(m.group(1)), "trimestre": int(m.group(2)), "icc": val})
    df_icc = pl.DataFrame(icc_rows).sort(["annee", "trimestre"])

    # Build monthly BT01 table (year, month) -> bt01
    bt_rows = []
    for tp, val in bt01_obs:
        m = re.match(r"^(\d{4})-(\d{2})$", tp)
        if m:
            yr, mo = int(m.group(1)), int(m.group(2))
            bt_rows.append({"annee": yr, "mois": mo, "bt01": val})
    df_bt = pl.DataFrame(bt_rows).sort(["annee", "mois"])

    # Full monthly grid 2014-01 -> 2026-12 so every DVF transaction joins cleanly
    months = [
        {"annee": y, "mois": m, "trimestre": (m - 1) // 3 + 1}
        for y in range(2014, 2027)
        for m in range(1, 13)
    ]
    df = (
        pl.DataFrame(months)
        .join(df_bt, on=["annee", "mois"], how="left")
        .join(df_icc, on=["annee", "trimestre"], how="left")
        .sort(["annee", "mois"])
    )

    # Backfill Jan-Sep 2014 BT01 using ICC ratio anchored at 2014-10 (first BT01 base 2010 observation)
    anchor_row = df.filter(pl.col("bt01").is_not_null()).head(1)
    anchor_bt01 = float(anchor_row["bt01"][0])
    anchor_icc = float(anchor_row["icc"][0])
    df = df.with_columns(
        pl.when(pl.col("bt01").is_not_null())
        .then(pl.col("bt01"))
        .when(pl.col("icc").is_not_null())
        .then(anchor_bt01 * (pl.col("icc") / anchor_icc))
        .otherwise(None)
        .alias("bt01")
    ).with_columns(
        pl.col("bt01").forward_fill(),
        pl.col("icc").forward_fill(),
    )

    # Normalize to Base 1.00 = 2020 annual mean
    bt01_2020 = float(df.filter(pl.col("annee") == 2020)["bt01"].mean())
    icc_2020 = float(df.filter(pl.col("annee") == 2020)["icc"].mean())
    df = df.with_columns(
        (pl.col("bt01") / bt01_2020).alias("bt01_idx_2020"),
        (pl.col("icc") / icc_2020).alias("icc_idx_2020"),
    )

    df.write_parquet(out_path, compression="zstd")
    logger.info(
        "Saved INSEE BT01/ICC (%d months): BT01_2014=%.1f -> BT01_2026=%.1f",
        df.height,
        float(df.filter((pl.col("annee") == 2014) & (pl.col("mois") == 1))["bt01"][0]),
        float(df.filter((pl.col("annee") == 2026) & (pl.col("mois") == 6))["bt01"][0]),
    )
    return out_path


def ingest_idfm_gares(cfg: ProjectConfig, force: bool = False) -> Path:
    """Download Île-de-France Mobilités rail stations and project coordinates to Lambert-93."""
    out_path = cfg.path("interim") / "idfm_gares.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping IDFM gares (already exists: %s)", out_path)
        return out_path

    raw_csv = cfg.path("raw_context") / "idfm_gares.csv"
    download_file(cfg.raw["enrichment"]["idfm_gares_url"], raw_csv)

    df = pl.read_csv(raw_csv, separator=";", ignore_errors=True)
    # geo_point_2d is "lat, lon"
    coords = df["geo_point_2d"].str.split_exact(", ", 1)
    df = df.with_columns(
        coords.struct.field("field_0").cast(pl.Float64, strict=False).alias("lat"),
        coords.struct.field("field_1").cast(pl.Float64, strict=False).alias("lon"),
    ).filter(pl.col("lat").is_not_null() & pl.col("lon").is_not_null())

    tr = Transformer.from_crs(cfg.crs_wgs84, cfg.crs_metric, always_xy=True)
    x_l93, y_l93 = tr.transform(df["lon"].to_numpy(), df["lat"].to_numpy())

    mode_upper = pl.col("mode").fill_null("").str.to_uppercase()
    df_out = df.select(
        pl.col("id_gares").cast(pl.Utf8),
        pl.col("nom_gares").cast(pl.Utf8),
        pl.col("mode").cast(pl.Utf8),
        pl.col("res_com").cast(pl.Utf8),
        pl.col("lon"),
        pl.col("lat"),
    ).with_columns(
        pl.Series("x_l93", x_l93, dtype=pl.Float64),
        pl.Series("y_l93", y_l93, dtype=pl.Float64),
        mode_upper.str.contains("METRO").alias("is_metro"),
        (mode_upper.str.contains("RER") | mode_upper.str.contains("TRAIN")).alias("is_rer_train"),
        mode_upper.str.contains("TRAM").alias("is_tram"),
    )
    df_out.write_parquet(out_path, compression="zstd")
    logger.info("Saved IDFM rail stations: %d rows -> %s", df_out.height, out_path)
    return out_path


def ingest_filosofi_idf(cfg: ProjectConfig, force: bool = False) -> Path:
    """Download INSEE Filosofi 2019 200 m grid, filter to IDF, and project centers to Lambert-93."""
    out_path = cfg.path("interim") / "filosofi_idf_200m.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping Filosofi 200m (already exists: %s)", out_path)
        return out_path

    raw_dir = cfg.path("raw_context")
    met_csv = raw_dir / "carreaux_200m_met.csv"
    if not met_csv.exists():
        zip_path = raw_dir / "filosofi_2019_200m_csv.zip"
        download_file(cfg.raw["enrichment"]["filosofi_200m_csv_url"], zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("Filosofi2019_carreaux_200m_csv.7z", path=raw_dir)
        seven_z = raw_dir / "Filosofi2019_carreaux_200m_csv.7z"
        subprocess.run(
            ["bsdtar", "-xf", str(seven_z), "-C", str(raw_dir), "carreaux_200m_met.csv"],
            check=True,
        )
        seven_z.unlink(missing_ok=True)

    idf_deps = set(cfg.departments)
    df = pl.read_csv(
        met_csv,
        columns=[
            "idcar_200m",
            "lcog_geo",
            "ind",
            "men",
            "men_pauv",
            "men_prop",
            "ind_snv",
            "men_surf",
            "men_coll",
            "men_mais",
            "log_soc",
            "log_av45",
            "log_45_70",
            "log_70_90",
            "log_ap90",
        ],
        schema_overrides={"idcar_200m": pl.Utf8, "lcog_geo": pl.Utf8},
        ignore_errors=True,
    )
    # Keep IDF cells (commune code starts with 75, 77, 78, 91, 92, 93, 94, 95)
    df = df.with_columns(pl.col("lcog_geo").str.slice(0, 2).alias("dep")).filter(
        pl.col("dep").is_in(list(idf_deps))
    )

    # Parse INSPIRE LAEA EPSG:3035 cell SW corner: CRS3035RES200mN{N}E{E} -> cell center (+100m)
    parsed = df["idcar_200m"].str.extract_groups(r"N(\d+)E(\d+)")
    n_3035 = parsed.struct.field("1").cast(pl.Float64).to_numpy() + 100.0
    e_3035 = parsed.struct.field("2").cast(pl.Float64).to_numpy() + 100.0

    tr = Transformer.from_crs("EPSG:3035", cfg.crs_metric, always_xy=True)
    x_l93, y_l93 = tr.transform(e_3035, n_3035)

    df_out = df.with_columns(
        pl.Series("filo_x_l93", x_l93, dtype=pl.Float64),
        pl.Series("filo_y_l93", y_l93, dtype=pl.Float64),
        # 200m x 200m = 0.04 km²
        (pl.col("ind") / 0.04).alias("filo_pop_dens_km2"),
        pl.when(pl.col("ind") > 0).then(pl.col("ind_snv") / pl.col("ind")).otherwise(None).alias("filo_rev_moy_ind"),
        pl.when(pl.col("men") > 0).then(pl.col("men_pauv") / pl.col("men")).otherwise(None).alias("filo_part_pauv"),
        pl.when(pl.col("men") > 0).then(pl.col("men_prop") / pl.col("men")).otherwise(None).alias("filo_part_prop"),
        pl.when(pl.col("men") > 0).then(pl.col("men_mais") / pl.col("men")).otherwise(None).alias("filo_part_mais"),
        pl.when(pl.col("men") > 0).then(pl.col("log_soc") / pl.col("men")).otherwise(None).alias("filo_part_log_soc"),
        pl.when(pl.col("men") > 0).then(pl.col("men_surf") / pl.col("men")).otherwise(None).alias("filo_surf_moy_men"),
    ).select(
        "idcar_200m",
        "filo_x_l93",
        "filo_y_l93",
        "filo_pop_dens_km2",
        "filo_rev_moy_ind",
        "filo_part_pauv",
        "filo_part_prop",
        "filo_part_mais",
        "filo_part_log_soc",
        "filo_surf_moy_men",
    )
    df_out.write_parquet(out_path, compression="zstd")
    logger.info("Saved Filosofi 200m IDF grid: %s cells -> %s", f"{df_out.height:,}", out_path)
    return out_path


def ingest_gpu_plu_idf(cfg: ProjectConfig, force: bool = False) -> Path:
    """Fetch GPU PLU zoning polygons (`wfs_du:zone_urba`) across IDF via tiled WFS and save GeoParquet."""
    out_path = cfg.path("interim") / "gpu_idf_zone_urba.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping GPU PLU zoning (already exists: %s)", out_path)
        return out_path

    wfs_base = cfg.raw["enrichment"]["gpu_wfs_url"]
    min_lon, min_lat, max_lon, max_lat = cfg.raw["enrichment"]["idf_bbox_wgs84"]

    # 8 x 6 spatial tiles (~0.26 deg x 0.19 deg) keep each WFS page fast (~0.5-2s)
    nx, ny = 8, 6
    xs = np.linspace(min_lon, max_lon, nx + 1)
    ys = np.linspace(min_lat, max_lat, ny + 1)

    seen_gids: set[int] = set()
    rows: list[dict] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "lvt-idf/0.1"})

    total_tiles = nx * ny
    tile_idx = 0
    for ix in range(nx):
        for iy in range(ny):
            tile_idx += 1
            bbox = f"{xs[ix]:.5f},{ys[iy]:.5f},{xs[ix+1]:.5f},{ys[iy+1]:.5f},CRS:84"
            start_index = 0
            page_size = 1000
            while True:
                params = {
                    "service": "WFS",
                    "version": "2.0.0",
                    "request": "GetFeature",
                    "typeNames": "wfs_du:zone_urba",
                    "outputFormat": "application/json",
                    "count": str(page_size),
                    "startIndex": str(start_index),
                    "bbox": bbox,
                }
                url = f"{wfs_base}?{urllib.parse.urlencode(params)}"
                data = None
                for attempt in range(3):
                    try:
                        resp = session.get(url, timeout=45)
                        resp.raise_for_status()
                        data = resp.json()
                        break
                    except (requests.RequestException, ValueError) as exc:
                        logger.warning(
                            "GPU WFS tile %d/%d start=%d attempt %d failed: %s",
                            tile_idx,
                            total_tiles,
                            start_index,
                            attempt + 1,
                            exc,
                        )
                if data is None:
                    break
                feats = data.get("features", [])
                if not feats:
                    break
                for ft in feats:
                    props = ft.get("properties") or {}
                    gid = props.get("gid")
                    geom_json = ft.get("geometry")
                    if gid is None or geom_json is None or gid in seen_gids:
                        continue
                    seen_gids.add(gid)
                    rows.append(
                        {
                            "gpu_gid": int(gid),
                            "plu_typezone": props.get("typezone"),
                            "plu_libelle": props.get("libelle"),
                            "plu_partition": props.get("partition"),
                            "geometry": shape(geom_json),
                        }
                    )
                if len(feats) < page_size:
                    break
                start_index += page_size
            if tile_idx % 12 == 0 or tile_idx == total_tiles:
                logger.info(
                    "GPU PLU progress: tile %d/%d -> %s unique zones collected",
                    tile_idx,
                    total_tiles,
                    f"{len(rows):,}",
                )

    gdf = gpd.GeoDataFrame(rows, crs=cfg.crs_wgs84).to_crs(cfg.crs_metric)
    gdf.to_parquet(out_path)
    logger.info("Saved GPU PLU IDF zones: %s polygons -> %s", f"{len(gdf):,}", out_path)
    return out_path
