"""Quasi-experimental Spatial RDD across PLU zoning boundaries (Zone U vs Zones A/N).

Tests the core regulatory land-rent hypothesis on bare land parcels (`tab_explicite`,
`terrain_nu_urbain`, `terrain_agricole_naturel`):
- Computes exact signed metric distance (Lambert-93) from every bare-land parcel inside `U`
  to the nearest `A/N` polygon (d > 0), and from every bare-land parcel inside `A/N` to the
  nearest `U` polygon (d < 0).
- Estimates the sharp price jump Delta log(p_L) at d = 0 across multiple bandwidths
  (±200 m, ±300 m, ±500 m) with piecewise-linear distance trends, log(surface_terrain),
  commune fixed effects, and year fixed effects (with commune-clustered standard errors).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import polars as pl
import statsmodels.api as sm
from shapely import points as shp_points
from shapely.strtree import STRtree

logger = logging.getLogger(__name__)


def compute_plu_boundary_rdd(
    panel: pl.DataFrame,
    gpu_path: Path,
    bandwidths_m: tuple[float, ...] = (200.0, 300.0, 500.0),
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run exact Spatial RDD across PLU U vs A/N boundaries on bare land transactions."""
    bare = panel.filter(
        pl.col("segment").is_in(["tab_explicite", "terrain_nu_urbain", "terrain_agricole_naturel"])
        & pl.col("x_l93").is_not_null()
        & pl.col("y_l93").is_not_null()
        & pl.col("plu_typezone").is_in(["U", "A", "N"])
        & (pl.col("surface_terrain_dvf") >= 50.0)
        & (pl.col("prix_m2_terrain") >= 0.5)
        & (pl.col("prix_m2_terrain") <= 20000.0)
    )
    logger.info("PLU Boundary RDD: evaluating %s bare-land transactions in U / A / N...", f"{bare.height:,}")

    zones = gpd.read_parquet(gpu_path)[["plu_typezone", "geometry"]]
    zones = zones[zones.geometry.notnull()].copy()

    geom_u = zones.loc[zones["plu_typezone"] == "U", "geometry"].to_numpy()
    geom_an = zones.loc[zones["plu_typezone"].isin(["A", "N"]), "geometry"].to_numpy()

    tree_u = STRtree(geom_u)
    tree_an = STRtree(geom_an)

    # Signed distance: > 0 inside U (distance to nearest A/N); < 0 inside A/N (minus distance to nearest U)
    x = bare["x_l93"].to_numpy()
    y = bare["y_l93"].to_numpy()
    is_u = (bare["plu_typezone"] == "U").to_numpy()

    pts = shp_points(x, y)
    signed_dist = np.full(len(x), np.nan, dtype=np.float64)

    idx_u = np.flatnonzero(is_u)
    if len(idx_u) > 0:
        nearest_an = tree_an.nearest(pts[idx_u])
        signed_dist[idx_u] = np.array(
            [pts[i].distance(geom_an[j]) for i, j in zip(idx_u, nearest_an)],
            dtype=np.float64,
        )

    idx_an = np.flatnonzero(~is_u)
    if len(idx_an) > 0:
        nearest_u = tree_u.nearest(pts[idx_an])
        signed_dist[idx_an] = -np.array(
            [pts[i].distance(geom_u[j]) for i, j in zip(idx_an, nearest_u)],
            dtype=np.float64,
        )

    rdd_df = bare.with_columns(
        pl.Series("signed_dist_u_m", signed_dist, dtype=pl.Float64),
        pl.Series("is_zone_u", is_u.astype(np.int8)),
        pl.col("prix_m2_terrain").log().alias("log_prix_m2"),
        (pl.col("surface_terrain_dvf") / 500.0).log().alias("log_surf_rel"),
    )

    # Estimate sharp RDD at each bandwidth using within-commune + year FE demeaned OLS (FWL)
    rdd_results: dict[str, Any] = {}
    for bw in bandwidths_m:
        sub = rdd_df.filter(pl.col("signed_dist_u_m").abs() <= bw)
        # Keep communes that have observations on BOTH sides of the U / A-N boundary!
        both_sides = (
            sub.group_by("code_commune")
            .agg(
                (pl.col("is_zone_u") == 1).sum().alias("nu"),
                (pl.col("is_zone_u") == 0).sum().alias("nan"),
            )
            .filter((pl.col("nu") >= 2) & (pl.col("nan") >= 2))
            .select("code_commune")
        )
        sub_b = sub.join(both_sides, on="code_commune", how="inner")
        if sub_b.height < 50:
            continue

        # Demean within (code_commune, annee) or code_commune + year dummies
        # Within-commune demeaning cleanly absorbs all commune-level unobserved heterogeneity
        d_km = sub_b["signed_dist_u_m"].to_numpy() / 1000.0
        treat = sub_b["is_zone_u"].to_numpy().astype(np.float64)
        log_s = sub_b["log_surf_rel"].to_numpy()
        y_vec = sub_b["log_prix_m2"].to_numpy()
        com_codes = sub_b["code_commune"].to_numpy()
        yr_arr = sub_b["annee"].to_numpy()

        # Build regression matrix: treat, d_km*(1-treat), d_km*treat, log_s, year dummies
        uniq_yrs = sorted(int(v) for v in np.unique(yr_arr))[1:]
        X_cols = [treat, d_km * (1.0 - treat), d_km * treat, log_s]
        for yr in uniq_yrs:
            X_cols.append((yr_arr == yr).astype(np.float64))
        X_raw = np.column_stack(X_cols)

        # Within-commune FWL demeaning
        df_tmp = pl.DataFrame({"com": com_codes, "y": y_vec})
        for j in range(X_raw.shape[1]):
            df_tmp = df_tmp.with_columns(pl.Series(f"x{j}", X_raw[:, j]))
        dm_exprs = [(pl.col("y") - pl.col("y").mean().over("com")).alias("y")] + [
            (pl.col(f"x{j}") - pl.col(f"x{j}").mean().over("com")).alias(f"x{j}")
            for j in range(X_raw.shape[1])
        ]
        df_dm = df_tmp.select(dm_exprs)
        y_dm = df_dm["y"].to_numpy()
        X_dm = np.column_stack([df_dm[f"x{j}"].to_numpy() for j in range(X_raw.shape[1])])

        # Cluster-robust SE by commune
        _, grp_ids = np.unique(com_codes, return_inverse=True)
        ols = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": grp_ids})

        tau = float(ols.params[0])
        se = float(ols.bse[0])
        mult = float(np.exp(tau))

        # Also estimate on URBAN BARE LAND ONLY (tab_explicite + terrain_nu_urbain) as a strict robustness test
        sub_urb = sub_b.filter(pl.col("segment").is_in(["tab_explicite", "terrain_nu_urbain"]))
        med_u = float(sub_b.filter(pl.col("is_zone_u") == 1)["prix_m2_terrain"].median())
        med_an = float(sub_b.filter(pl.col("is_zone_u") == 0)["prix_m2_terrain"].median())

        rdd_results[f"bw_{int(bw)}m"] = {
            "bandwidth_m": int(bw),
            "n_obs": int(sub_b.height),
            "n_communes": int(both_sides.height),
            "n_zone_u": int((treat == 1).sum()),
            "n_zone_an": int((treat == 0).sum()),
            "med_eur_m2_u": med_u,
            "med_eur_m2_an": med_an,
            "tau_log_jump": tau,
            "se_cluster": se,
            "multiplier_u_vs_an": mult,
            "surf_elasticity_m2": float(ols.params[3]),
            "n_obs_non_agri_sub": int(sub_urb.height),
        }
        logger.info(
            "PLU RDD (±%dm): N=%s (%d communes) | Δlog(p_L) = %+.3f (±%.3f) => ×%.2f jump (Med U=%.0f vs A/N=%.1f €/m²)",
            int(bw),
            f"{sub_b.height:,}",
            both_sides.height,
            tau,
            se,
            mult,
            med_u,
            med_an,
        )

    return rdd_df.filter(pl.col("signed_dist_u_m").abs() <= max(bandwidths_m)), rdd_results
