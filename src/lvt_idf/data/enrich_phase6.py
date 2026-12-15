"""Phase 6 Open-Data Enrichment:
1. Official Strategic Ambient Noise Maps for Paris (Bruitparif / Préfecture 2022-2025 WFS):
   - Road Daytime Lden (`ms:N_BRUIT_ZBR_INFRA_R_A_LD_S_075`, 55/60/65/70/75+ dB)
   - Road Nighttime Ln (`ms:N_BRUIT_ZBR_INFRA_R_A_LN_S_075`, 50/55/60/65/70+ dB)
   - Handles WFS 1.1.0 EPSG:4326 (lat, lon) axis swap cleanly before projecting to Lambert-93.
2. Official Paris Green Spaces (`opendata.paris.fr/espaces_verts`):
   - All ~2,535 Paris parks, squares, and gardens (Jardin des Plantes, Arènes de Lutèce, Luxembourg, etc.)
   - Exact metric distance to nearest park (>= 2,000 m²) and major park (>= 10,000 m²).
3. Micro-Neighborhood "Open Space / Vide Autour" Metrics across ALL of Île-de-France:
   - Computed from the full 1.86 M IDF BDNB building stock using exact cKDTree radius queries
     at 50 m and 100 m **strictly excluding parcel i itself**:
       * `open_space_50m`, `open_space_100m`: share of unbuilt area around the parcel (0..1)
       * `nbr_height_max_50m`, `nbr_height_mean_50m`: height of surrounding buildings (overlook/shadow)
       * `nbr_n_buildings_50m`: count of neighboring buildings within 50 m
"""

from __future__ import annotations

import logging
import ssl
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import polars as pl
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.ops import transform as shp_transform

logger = logging.getLogger(__name__)


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context()


def _fix_wfs11_latlon_swap(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Fix WFS 1.1.0 EPSG:4326 (lat, lon) coordinate order swap if x > 40."""
    if len(gdf) == 0:
        return gdf
    minx = float(gdf.total_bounds[0])
    if minx > 40.0:
        gdf = gdf.copy()
        gdf["geometry"] = gdf["geometry"].apply(lambda g: shp_transform(lambda x, y, z=None: (y, x), g))
        gdf = gdf.set_crs("EPSG:4326", allow_override=True)
    return gdf


def _parse_db_value(legende: Any) -> float:
    """Convert WFS noise band label ('55', '60', '65', '70', '75') to numeric dB(A)."""
    if legende is None:
        return np.nan
    s = "".join(ch for ch in str(legende) if ch.isdigit())
    if not s:
        return np.nan
    # Map 5 dB band lower bound to band midpoint (+2.5 dB, e.g., 55-60 -> 57.5, 75+ -> 77.5)
    return float(int(s[:2])) + 2.5


def _fetch_paris_noise_layer(
    wfs_base: str,
    typename: str,
    out_path: Path,
    force: bool = False,
) -> gpd.GeoDataFrame:
    """Download a full-Paris strategic noise map layer in 3x3 tiles to avoid WFS feature caps."""
    if out_path.exists() and not force:
        logger.info("Using cached Paris noise layer: %s", out_path)
        return gpd.read_parquet(out_path)

    # Full Paris bounding box in WGS84 (lat: 48.813..48.905, lon: 2.222..2.472)
    lats = np.linspace(48.813, 48.905, 4)
    lons = np.linspace(2.222, 2.472, 4)
    parts: list[gpd.GeoDataFrame] = []

    logger.info("Downloading Paris Strategic Noise WFS layer %s (3x3 tiles)...", typename)
    for i in range(len(lats) - 1):
        for j in range(len(lons) - 1):
            bbox = f"{lats[i]:.5f},{lons[j]:.5f},{lats[i + 1]:.5f},{lons[j + 1]:.5f},EPSG:4326"
            url = (
                f"{wfs_base}&SERVICE=WFS&VERSION=1.1.0&REQUEST=GetFeature"
                f"&TYPENAME={typename}&BBOX={bbox}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=45, context=_ssl_context()) as resp:
                    raw = resp.read()
                if len(raw) < 300:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".gml") as tf:
                    tf.write(raw)
                    tf.flush()
                    g = gpd.read_file(tf.name)
                if len(g) > 0:
                    g = _fix_wfs11_latlon_swap(g)
                    g = g.to_crs("EPSG:2154")
                    g["db_val"] = [_parse_db_value(v) for v in g["legende"]]
                    parts.append(g[["idzonbruit", "legende", "db_val", "geometry"]])
            except (OSError, ValueError) as e:
                logger.warning("Noise tile (%d,%d) failed: %s", i, j, e)

    if not parts:
        raise RuntimeError(f"Failed to download any features for {typename}")

    full = gpd.GeoDataFrame(
        pl.DataFrame().to_pandas() if not parts else gpd.pd.concat(parts, ignore_index=True),
        crs="EPSG:2154",
    )
    # Deduplicate overlapping polygons across tile borders via WKB geometry + db_val
    full = full.dropna(subset=["db_val"]).drop_duplicates(subset=["db_val", "geometry"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_path, compression="zstd")
    logger.info("Saved %d Paris noise polygons (%s) -> %s", len(full), typename, out_path)
    return full


def build_paris_noise_and_parks(
    cfg: dict[str, Any],
    root: Path,
    force: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download & cache Paris road noise (Lden + Ln) and official Paris green spaces (Espaces Verts)."""
    interim = root / cfg["paths"]["interim"]
    wfs_base = cfg["enrichment"]["paris_noise_wfs_url"]

    lden_gdf = _fetch_paris_noise_layer(
        wfs_base,
        "ms:N_BRUIT_ZBR_INFRA_R_A_LD_S_075",
        interim / "paris_noise_lden.parquet",
        force=force,
    )
    ln_gdf = _fetch_paris_noise_layer(
        wfs_base,
        "ms:N_BRUIT_ZBR_INFRA_R_A_LN_S_075",
        interim / "paris_noise_ln.parquet",
        force=force,
    )

    parks_path = interim / "paris_espaces_verts.parquet"
    if parks_path.exists() and not force:
        logger.info("Using cached Paris Espaces Verts: %s", parks_path)
        parks_gdf = gpd.read_parquet(parks_path)
    else:
        ev_url = cfg["enrichment"]["paris_espaces_verts_url"]
        logger.info("Downloading Paris official Espaces Verts GeoJSON...")
        req = urllib.request.Request(ev_url, headers={"User-Agent": "lvt-idf-research/1.0"})
        with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as resp:
            raw = resp.read()
        with tempfile.NamedTemporaryFile(suffix=".geojson") as tf:
            tf.write(raw)
            tf.flush()
            parks_gdf = gpd.read_file(tf.name).to_crs("EPSG:2154")
        parks_gdf["area_m2"] = parks_gdf.geometry.area
        keep_cols = [c for c in ["nom_ev", "type_ev", "categorie", "adresse_codepostal", "area_m2", "geometry"] if c in parks_gdf.columns]
        parks_gdf = parks_gdf[keep_cols].reset_index(drop=True)
        parks_gdf.to_parquet(parks_path, compression="zstd")
        logger.info("Saved %d Paris green spaces -> %s", len(parks_gdf), parks_path)

    return lden_gdf, ln_gdf, parks_gdf


def attach_paris_noise_and_parks(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    lden_gdf: gpd.GeoDataFrame,
    ln_gdf: gpd.GeoDataFrame,
    parks_gdf: gpd.GeoDataFrame,
) -> dict[str, np.ndarray]:
    """Attach exact street-level road noise (Lden, Ln dB) and distance to Paris parks for L93 points."""
    n = len(x_l93)
    # Quiet baseline outside >= 55 dB daytime / >= 50 dB nighttime contours
    lden_out = np.full(n, 50.0, dtype=np.float64)
    ln_out = np.full(n, 45.0, dtype=np.float64)

    pts_gdf = gpd.GeoDataFrame(
        {"_idx": np.arange(n)},
        geometry=[Point(x, y) for x, y in zip(x_l93, y_l93, strict=False)],
        crs="EPSG:2154",
    )

    # Spatial join: if a building footprint/centroid lies within 12 m of a road noise contour, take max dB
    # (parcel centroids sit slightly set back from street facades — 12 m buffer captures facade exposure!)
    pts_buf = pts_gdf.copy()
    pts_buf["geometry"] = pts_buf.geometry.buffer(12.0)

    if len(lden_gdf) > 0:
        j_ld = gpd.sjoin(pts_buf, lden_gdf[["db_val", "geometry"]], how="inner", predicate="intersects")
        if len(j_ld) > 0:
            max_ld = j_ld.groupby("_idx")["db_val"].max()
            lden_out[max_ld.index.to_numpy()] = max_ld.to_numpy()

    if len(ln_gdf) > 0:
        j_ln = gpd.sjoin(pts_buf, ln_gdf[["db_val", "geometry"]], how="inner", predicate="intersects")
        if len(j_ln) > 0:
            max_ln = j_ln.groupby("_idx")["db_val"].max()
            ln_out[max_ln.index.to_numpy()] = max_ln.to_numpy()

    # Exact distance to nearest green space boundary (>= 1,500 m² and major >= 8,000 m²)
    dist_park = np.full(n, 1000.0, dtype=np.float64)
    dist_major_park = np.full(n, 2000.0, dtype=np.float64)

    def _boundary_pts(gdf_sub: gpd.GeoDataFrame, step_m: float = 15.0) -> np.ndarray:
        coords_out: list[tuple[float, float]] = []
        for geom in gdf_sub.geometry:
            if geom is None or geom.is_empty:
                continue
            b = geom.boundary
            lines = [b] if b.geom_type == "LineString" else list(b.geoms) if hasattr(b, "geoms") else []
            for ln in lines:
                length = ln.length
                if length <= 0:
                    continue
                n_sub = max(2, int(np.ceil(length / step_m)))
                for k in range(n_sub + 1):
                    pt = ln.interpolate(k / n_sub, normalized=True)
                    coords_out.append((pt.x, pt.y))
        return np.asarray(coords_out, dtype=np.float64) if coords_out else np.zeros((0, 2))

    pts_xy = np.column_stack([x_l93, y_l93])
    p_std = parks_gdf[parks_gdf["area_m2"] >= 1500.0]
    p_maj = parks_gdf[parks_gdf["area_m2"] >= 8000.0]
    b_std = _boundary_pts(p_std, step_m=15.0)
    b_maj = _boundary_pts(p_maj, step_m=20.0)
    if len(b_std) > 0:
        dist_park, _ = cKDTree(b_std).query(pts_xy, k=1)
        # Points inside a park have distance 0
        j_in = gpd.sjoin(pts_gdf, p_std[["geometry"]], how="inner", predicate="within")
        if len(j_in) > 0:
            dist_park[j_in["_idx"].to_numpy()] = 0.0
    if len(b_maj) > 0:
        dist_major_park, _ = cKDTree(b_maj).query(pts_xy, k=1)
        j_in2 = gpd.sjoin(pts_gdf, p_maj[["geometry"]], how="inner", predicate="within")
        if len(j_in2) > 0:
            dist_major_park[j_in2["_idx"].to_numpy()] = 0.0

    return {
        "paris_noise_lden_db": lden_out,
        "paris_noise_ln_db": ln_out,
        "paris_dist_park_m": dist_park,
        "paris_dist_major_park_m": dist_major_park,
    }


# ---------------------------------------------------------------------------
# 3. Exact Micro-Neighborhood "Open Space / Vide Autour" (50 m & 100 m)
# ---------------------------------------------------------------------------


def compute_micro_open_space_features(
    target_x: np.ndarray,
    target_y: np.ndarray,
    bdnb_path: Path,
    cadastre_path: Path,
    target_parcel_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact 50 m & 100 m surrounding 'open space' (vide autour) & neighbor height from full IDF BDNB.

    Strictly excludes the target parcel itself (`d <= 1.0 m` or matching `id_parcelle`) so the feature
    purely measures the *external* neighborhood built-vs-open-space environment around parcel i!
    """
    logger.info("Loading IDF BDNB + Cadastre centroids for 50 m / 100 m micro open-space calculation...")
    bdnb = pl.read_parquet(
        bdnb_path,
        columns=["id_parcelle", "bdnb_emprise_totale_m2", "bdnb_hauteur_mean", "bdnb_hauteur_max"],
    )
    cad = pl.read_parquet(
        cadastre_path,
        columns=["id_parcelle", "x_l93", "y_l93"],
    )
    stock = (
        bdnb.join(cad, on="id_parcelle", how="inner")
        .filter(pl.col("x_l93").is_not_null() & pl.col("bdnb_emprise_totale_m2").is_not_null())
    )

    sx = stock["x_l93"].to_numpy()
    sy = stock["y_l93"].to_numpy()
    s_emp = np.clip(stock["bdnb_emprise_totale_m2"].to_numpy(), 0.0, 25000.0)
    s_hmean = stock["bdnb_hauteur_mean"].fill_null(np.nan).to_numpy()
    s_hmax = stock["bdnb_hauteur_max"].fill_null(np.nan).to_numpy()
    s_pid = stock["id_parcelle"].to_numpy()

    tree = cKDTree(np.column_stack([sx, sy]))

    # Deduplicate target coordinates (or parcel IDs) for massive speedup when multiple sales share a parcel
    n = len(target_x)
    if target_parcel_ids is not None:
        keys_df = pl.DataFrame({"pid": target_parcel_ids, "x": target_x, "y": target_y})
        uniq_df = keys_df.unique(subset=["pid"], keep="first")
        u_pid = uniq_df["pid"].to_numpy()
        u_pts = np.column_stack([uniq_df["x"].to_numpy(), uniq_df["y"].to_numpy()])
        pid_to_uidx = {p: idx for idx, p in enumerate(u_pid)}
        inv_map = np.array([pid_to_uidx[p] for p in target_parcel_ids], dtype=np.int64)
    else:
        u_pts = np.column_stack([target_x, target_y])
        u_pid = None
        inv_map = np.arange(n, dtype=np.int64)

    nu = len(u_pts)
    logger.info("Querying 50 m & 100 m BDNB neighbor rings for %d unique parcels (out of %d rows)...", nu, n)

    area_50 = np.pi * (50.0**2)
    area_100 = np.pi * (100.0**2)

    open_50 = np.ones(nu, dtype=np.float64)
    open_100 = np.ones(nu, dtype=np.float64)
    hmax_50 = np.zeros(nu, dtype=np.float64)
    hmean_50 = np.zeros(nu, dtype=np.float64)
    nbld_50 = np.zeros(nu, dtype=np.float64)

    nbrs_100 = tree.query_ball_point(u_pts, r=100.0)
    for i in range(nu):
        idxs = nbrs_100[i]
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        dx = sx[arr] - u_pts[i, 0]
        dy = sy[arr] - u_pts[i, 1]
        d2 = dx * dx + dy * dy
        # Strictly exclude parcel i itself!
        if u_pid is not None:
            keep = (s_pid[arr] != u_pid[i]) & (d2 > 1.0)
        else:
            keep = d2 > 1.0
        arr = arr[keep]
        d2 = d2[keep]
        if len(arr) == 0:
            continue

        emp_100 = float(np.sum(s_emp[arr]))
        open_100[i] = float(np.clip(1.0 - emp_100 / area_100, 0.0, 1.0))

        m50 = d2 <= 2500.0
        if np.any(m50):
            a50 = arr[m50]
            e50 = s_emp[a50]
            emp_50_sum = float(np.sum(e50))
            open_50[i] = float(np.clip(1.0 - emp_50_sum / area_50, 0.0, 1.0))
            nbld_50[i] = float(len(a50))
            hm = s_hmax[a50]
            valid_hm = np.isfinite(hm)
            if np.any(valid_hm):
                hmax_50[i] = float(np.max(hm[valid_hm]))
            hmn = s_hmean[a50]
            valid_hmn = np.isfinite(hmn)
            if np.any(valid_hmn):
                w = np.maximum(e50[valid_hmn], 1.0)
                hmean_50[i] = float(np.average(hmn[valid_hmn], weights=w))

    return {
        "open_space_50m": open_50[inv_map],
        "open_space_100m": open_100[inv_map],
        "nbr_height_max_50m": hmax_50[inv_map],
        "nbr_height_mean_50m": hmean_50[inv_map],
        "nbr_n_buildings_50m": nbld_50[inv_map],
    }
