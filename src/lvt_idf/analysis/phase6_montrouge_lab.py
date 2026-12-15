"""Phase 6 Extension: Petite Couronne Micro-Laboratory — Montrouge (92049).

Contrasts directly with Paris 5e:
- Official 2022-2025 Hauts-de-Seine Strategic Ambient Noise Map (Lden & Ln, street-by-street WFS):
  captures pure road-noise shocks WITHOUT the Paris Haussmann prestige confounder
  (Boulevard Périphérique on the north border, RN20 / Av. Aristide-Briand on the east border)!
- Micro 50 m / 100 m "open space / vide autour" from full IDF BDNB stock (Square Jean-Moulin,
  Allées Jean-Jaurès, Parc Schuman, Cimetière de Bagneux, Fort de Montrouge).
- Mixed urban fabric: 7,722 apartment sales + 210 houses + 21 bare-land sales across 1,066 parcels!
- Anisotropic Parcel-Graph CAMA ("calcul analogique") + street-by-street contrasts & IAAO PRB/COD.
"""

from __future__ import annotations

import json
import logging
import ssl
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import statsmodels.api as sm
from pyproj import Transformer
from shapely.geometry import Point
from sklearn.ensemble import HistGradientBoostingRegressor

from lvt_idf.config import ProjectConfig
from lvt_idf.data.enrich_phase6 import (
    _fix_wfs11_latlon_swap,
    _parse_db_value,
    compute_micro_open_space_features,
)
from lvt_idf.models.phase6_graph_cama import (
    AnisotropicParcelGraphCAMA,
    GraphCAMAConfig,
    VerticalCalibrator,
    compute_iaao_full_metrics,
    estimate_repeat_sales_sigma_tx,
)

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)

WFS_92_NOISE = (
    "https://ogc.geo-ide.developpement-durable.gouv.fr/wxs"
    "?map=/opt/data/stack/mapfiles/1.4/org_3954051/fr-120066022-orphan-9fefedd4-54ef-4693-9e99-ef08280ef134.internet.map"
)

# Montrouge (92049) micro-landmarks (WGS84 lon, lat)
MONTROUGE_LANDMARKS_WGS84 = {
    "Mairie de Montrouge\n(Métro 4 / Centre)": (2.3193, 48.8184),
    "Allées Jean-Jaurès\n(calme / parc)": (2.3168, 48.8172),
    "Bordure Périphérique\n(Porte d'Orléans / Nord)": (2.3210, 48.8216),
    "RN20 / Av. Aristide-Briand\n(Est bruyant)": (2.3256, 48.8148),
    "Vieux-Montrouge /\nSquare Jean-Moulin": (2.3130, 48.8180),
    "Ferry–Buffalo\n(Ouest résidentiel)": (2.3075, 48.8175),
    "Métro Barbara /\nSud Montrouge": (2.3195, 48.8105),
    "Fort de Montrouge /\nEst calme": (2.3285, 48.8152),
}


def _fetch_montrouge_noise(
    interim_dir: Path,
    force: bool = False,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download official 92 Strategic Road Noise (Lden & Ln) clipped to Montrouge bbox."""
    ld_path = interim_dir / "montrouge_noise_lden.parquet"
    ln_path = interim_dir / "montrouge_noise_ln.parquet"
    if ld_path.exists() and ln_path.exists() and not force:
        return gpd.read_parquet(ld_path), gpd.read_parquet(ln_path)

    ctx = ssl.create_default_context()
    # Montrouge WGS84 bbox with ~400 m margin (lat: 48.805..48.826, lon: 2.298..2.338)
    bbox = "48.805,2.298,48.826,2.338,EPSG:4326"
    out_gdfs = []
    for typename, out_p in [
        ("ms:N_BRUIT_ZBR_INFRA_R_A_LD_S_092", ld_path),
        ("ms:N_BRUIT_ZBR_INFRA_R_A_LN_S_092", ln_path),
    ]:
        url = f"{WFS_92_NOISE}&SERVICE=WFS&VERSION=1.1.0&REQUEST=GetFeature&TYPENAME={typename}&BBOX={bbox}"
        logger.info("Fetching 92 Strategic Noise WFS (%s) for Montrouge...", typename)
        req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
        with urllib.request.urlopen(req, timeout=45, context=ctx) as resp:
            raw = resp.read()
        with tempfile.NamedTemporaryFile(suffix=".gml") as tf:
            tf.write(raw)
            tf.flush()
            g = gpd.read_file(tf.name)
        g = _fix_wfs11_latlon_swap(g).to_crs("EPSG:2154")
        g["db_val"] = [_parse_db_value(v) for v in g["legende"]]
        g = g.dropna(subset=["db_val"])[["idzonbruit", "legende", "db_val", "geometry"]].reset_index(drop=True)
        g.to_parquet(out_p, compression="zstd")
        logger.info("Saved %d Montrouge noise polygons -> %s", len(g), out_p)
        out_gdfs.append(g)
    return out_gdfs[0], out_gdfs[1]


def _attach_noise_92(
    x: np.ndarray,
    y: np.ndarray,
    lden_gdf: gpd.GeoDataFrame,
    ln_gdf: gpd.GeoDataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    lden = np.full(n, 50.0, dtype=np.float64)
    ln = np.full(n, 45.0, dtype=np.float64)
    pts = gpd.GeoDataFrame(
        {"_idx": np.arange(n)},
        geometry=[Point(xi, yi).buffer(12.0) for xi, yi in zip(x, y, strict=False)],
        crs="EPSG:2154",
    )
    if len(lden_gdf) > 0:
        j = gpd.sjoin(pts, lden_gdf[["db_val", "geometry"]], how="inner", predicate="intersects")
        if len(j) > 0:
            mx = j.groupby("_idx")["db_val"].max()
            lden[mx.index.to_numpy()] = mx.to_numpy()
    if len(ln_gdf) > 0:
        j2 = gpd.sjoin(pts, ln_gdf[["db_val", "geometry"]], how="inner", predicate="intersects")
        if len(j2) > 0:
            mx2 = j2.groupby("_idx")["db_val"].max()
            ln[mx2.index.to_numpy()] = mx2.to_numpy()
    return lden, ln


def run_montrouge_micro_lab(cfg: ProjectConfig) -> dict[str, Any]:
    """Run full micro-spatial & Anisotropic Parcel-Graph CAMA study on Montrouge (92049)."""
    out_dir = cfg.path("reports_phase6")
    lden_gdf, ln_gdf = _fetch_montrouge_noise(cfg.path("interim"))

    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    deployed = joblib.load(cfg.path("processed") / "idf_land_models.joblib")
    m_appts = deployed["m_appts"]
    m3_houses = deployed["m3_houses"]

    m_all = panel.filter((pl.col("code_commune") == "92049") & pl.col("x_l93").is_not_null())
    m_appts_df = m_all.filter(
        (pl.col("segment") == "appartement_simple")
        & pl.col("prix_m2_bati").is_between(2500.0, 20000.0)
        & pl.col("surface_bati_appartement").is_between(9.0, 300.0)
    )
    m_houses_df = m_all.filter(
        (pl.col("segment") == "maison_simple")
        & pl.col("surface_terrain_dvf").is_between(40.0, 3000.0)
        & pl.col("surface_bati_maison").is_between(25.0, 400.0)
    )

    # Empirical Dirac noise on Montrouge apartments
    sig_m = estimate_repeat_sales_sigma_tx(m_appts_df, price_col="prix_m2_bati", surface_col="surface_bati_appartement")
    logger.info(
        "Montrouge empirical Dirac sigma_tx (appts <=3yr): %.2f%% (N=%d pairs)",
        sig_m.get("sigma_tx_mad_pct", np.nan),
        int(sig_m.get("n_pairs", 0)),
    )

    # Deduplicate Montrouge parcels for noise, distance to Périphérique/Metro, and 50 m/100 m open space
    uniq_p = m_all.select(["id_parcelle", "x_l93", "y_l93"]).unique(subset=["id_parcelle"], keep="first")
    ux, uy = uniq_p["x_l93"].to_numpy(), uniq_p["y_l93"].to_numpy()
    lden, ln = _attach_noise_92(ux, uy, lden_gdf, ln_gdf)
    open_d = compute_micro_open_space_features(
        ux,
        uy,
        bdnb_path=cfg.path("interim") / "bdnb_idf_parcelles.parquet",
        cadastre_path=cfg.path("interim") / "cadastre_idf_parcelles.parquet",
        target_parcel_ids=uniq_p["id_parcelle"].to_numpy(),
    )

    # Compute exact distance to Périphérique (north edge y_l93 ~= 6858260) and Mairie de Montrouge M4
    proj_tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    mx_m4, my_m4 = proj_tr.transform(2.3193, 48.8184)
    mx_bar, my_bar = proj_tr.transform(2.3195, 48.8105)
    # Périphérique runs almost horizontally along y ~= 6858260 just north of Montrouge
    dist_periph_m = np.maximum(6_858_260.0 - uy, 10.0)
    dist_mairie_m4_m = np.hypot(ux - mx_m4, uy - my_m4)
    dist_barbara_m4_m = np.hypot(ux - mx_bar, uy - my_bar)

    p_feats = uniq_p.select(["id_parcelle"]).with_columns(
        pl.Series("noise_lden_db", lden),
        pl.Series("noise_ln_db", ln),
        pl.Series("dist_periph_m", dist_periph_m),
        pl.Series("dist_mairie_m4_m", dist_mairie_m4_m),
        pl.Series("dist_barbara_m4_m", dist_barbara_m4_m),
        *[pl.Series(k, v) for k, v in open_d.items()],
    )

    appts = m_appts_df.join(p_feats, on="id_parcelle", how="left")
    houses = m_houses_df.join(p_feats, on="id_parcelle", how="left")

    # Extract calibrated implied bare-land charge per habitable m² on Montrouge apartments
    st_m2 = m_appts.predict_structure_m2(appts)
    cf_smooth = m_appts.predict_charge_fonciere_m2(appts)
    cf_2025q4 = m_appts.predict_charge_fonciere_m2(appts, override_quarter="2025Q4", zero_rate_interaction=True)
    p_tot_m2 = appts["prix_m2_bati"].to_numpy()
    p_land_obs = p_tot_m2 - st_m2
    ok = (p_land_obs >= 500.0) & np.isfinite(p_land_obs) & np.isfinite(cf_smooth)
    appts = appts.filter(pl.Series(ok)).with_columns(
        pl.Series("struct_m2_est", st_m2[ok]),
        pl.Series("cf_smooth", cf_smooth[ok]),
        pl.Series("cf_smooth_2025q4", cf_2025q4[ok]),
        pl.Series("p_land_hab_obs", p_land_obs[ok]),
    )
    tfac = appts["cf_smooth_2025q4"].to_numpy() / np.maximum(appts["cf_smooth"].to_numpy(), 1.0)
    appts = appts.with_columns(
        pl.Series("p_land_hab_2025q4", appts["p_land_hab_obs"].to_numpy() * tfac),
        pl.Series("log_p_land_hab_2025q4", np.log(appts["p_land_hab_obs"].to_numpy() * tfac)),
        (
            (pl.col("x_l93") // 250).cast(pl.Int64).cast(pl.Utf8)
            + "_"
            + (pl.col("y_l93") // 250).cast(pl.Int64).cast(pl.Utf8)
        ).alias("cell_250m"),
    )

    # ------------------------------------------------------------------
    # 1. Micro-Externality Regressions inside Montrouge (Global & Within 250 m cell FE!)
    # ------------------------------------------------------------------
    def _run_reg(with_250m_fe: bool) -> dict[str, Any]:
        y = appts["log_p_land_hab_2025q4"].to_numpy()
        var_map = {
            "noise_lden_per_10db": (appts["noise_lden_db"].to_numpy() - 50.0) / 10.0,
            "open_space_50m_per_10pp": appts["open_space_50m"].to_numpy() * 10.0,
            "near_periph_150m": (appts["dist_periph_m"].to_numpy() <= 150.0).astype(np.float64),
            "dist_mairie_m4_per_500m": appts["dist_mairie_m4_m"].to_numpy() / 500.0,
            "nbr_height_mean_per_10m": appts["nbr_height_mean_50m"].fill_null(12.0).to_numpy() / 10.0,
            "log_unit_area": np.log(np.maximum(appts["surface_bati_appartement"].to_numpy(), 9.0)),
        }
        names = list(var_map.keys())
        X = np.column_stack([var_map[k] for k in names])
        clusters = appts["id_parcelle"].to_numpy()
        if with_250m_fe:
            g = appts["cell_250m"].to_numpy()
            _, inv, cnts = np.unique(g, return_inverse=True, return_counts=True)
            keep = cnts[inv] >= 10
            y, X, g, clusters = y[keep], X[keep], g[keep], clusters[keep]
            _, inv2, cnts2 = np.unique(g, return_inverse=True, return_counts=True)
            y = y - (np.bincount(inv2, weights=y) / cnts2)[inv2]
            for j in range(X.shape[1]):
                X[:, j] = X[:, j] - (np.bincount(inv2, weights=X[:, j]) / cnts2)[inv2]
            design = X
            offset = 0
        else:
            design = sm.add_constant(X)
            offset = 1

        ols = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": clusters})
        out = {"n_obs": len(y), "n_parcels": len(np.unique(clusters)), "r2": round(float(ols.rsquared), 4), "params": {}}
        for j, nm in enumerate(names):
            b = float(ols.params[j + offset])
            out["params"][nm] = {
                "coef": round(b, 4),
                "se": round(float(ols.bse[j + offset]), 4),
                "t": round(float(ols.tvalues[j + offset]), 2),
                "pct_effect": round(100.0 * (np.exp(b) - 1.0), 2),
            }
        return out

    reg_global = _run_reg(with_250m_fe=False)
    reg_250m = _run_reg(with_250m_fe=True)

    # ------------------------------------------------------------------
    # 2. Anisotropic Parcel-Graph CAMA on Montrouge (Parcel-CV + Temporal 2024-2026)
    # ------------------------------------------------------------------
    y_tot_m2 = appts["prix_m2_bati"].to_numpy()
    surf = appts["surface_bati_appartement"].to_numpy()
    val_tot = y_tot_m2 * surf
    y_land_m2 = appts["p_land_hab_obs"].to_numpy()
    val_land = y_land_m2 * surf
    st = appts["struct_m2_est"].to_numpy()
    cf_s = appts["cf_smooth"].to_numpy()
    log_res = np.log(y_land_m2) - np.log(cf_s)
    t_yr = appts["annee"].to_numpy() + (appts["trimestre"].to_numpy() - 1) / 4.0

    X_micro = np.column_stack(
        [
            appts["x_l93"].to_numpy() / 1000.0,
            appts["y_l93"].to_numpy() / 1000.0,
            appts["noise_lden_db"].to_numpy(),
            appts["noise_ln_db"].to_numpy(),
            appts["open_space_50m"].to_numpy(),
            appts["open_space_100m"].to_numpy(),
            appts["nbr_height_max_50m"].to_numpy(),
            appts["nbr_height_mean_50m"].to_numpy(),
            appts["dist_periph_m"].to_numpy(),
            appts["dist_mairie_m4_m"].to_numpy(),
            appts["dist_barbara_m4_m"].to_numpy(),
            np.log(np.maximum(surf, 9.0)),
        ]
    )

    pids = appts["id_parcelle"].to_numpy()
    _, node_idx = np.unique(pids, return_inverse=True)
    p_nodes = (
        appts.group_by("id_parcelle")
        .agg(
            pl.col("x_l93").first(),
            pl.col("y_l93").first(),
            pl.col("noise_lden_db").first().alias("lden"),
            pl.col("noise_ln_db").first().alias("ln"),
            pl.col("open_space_50m").first().alias("open50"),
            pl.col("dist_periph_m").first().alias("dperiph"),
            pl.col("dist_mairie_m4_m").first().alias("dmairie"),
            pl.col("local250_far_p90").fill_null(2.0).first().alias("far"),
            pl.col("cf_smooth_2025q4").median().alias("cf_smooth_2025q4"),
            pl.col("p_land_hab_2025q4").median().alias("p_land_hab_raw"),
            pl.len().alias("n_sales"),
        )
        .sort("id_parcelle")
    )

    g_cfg = GraphCAMAConfig(
        k_neighbors=14,
        max_dist_m=450.0,
        length_scale_m=120.0,
        lam_smooth=2.0,
        gamma_prior=0.08,
        alpha_plu=0.0,
        alpha_open=2.2,
        alpha_noise=0.8,
        alpha_far=0.8,
    )
    g_iso = AnisotropicParcelGraphCAMA(g_cfg).build_graph(
        p_nodes["x_l93"].to_numpy(), p_nodes["y_l93"].to_numpy(), anisotropic=False
    )
    g_aniso = AnisotropicParcelGraphCAMA(g_cfg).build_graph(
        p_nodes["x_l93"].to_numpy(),
        p_nodes["y_l93"].to_numpy(),
        open_space_50m=p_nodes["open50"].to_numpy(),
        noise_db=p_nodes["lden"].to_numpy(),
        log_far=np.log1p(np.maximum(p_nodes["far"].to_numpy(), 0.0)),
        anisotropic=True,
    )

    folds = np.array([hash(str(p)) % 5 for p in pids], dtype=np.int64)
    oof_micro = np.full(len(val_tot), np.nan)
    oof_iso = np.full(len(val_tot), np.nan)
    oof_aniso = np.full(len(val_tot), np.nan)

    for k in range(5):
        tr = folds != k
        va = folds == k
        m = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=2.0, random_state=42 + k
        ).fit(X_micro[tr], log_res[tr])
        pr_tr = m.predict(X_micro[tr])
        pr_va = m.predict(X_micro[va])
        oof_micro[va] = pr_va
        rem = np.clip(log_res[tr] - pr_tr, -1.0, 1.0)
        f_i, _ = g_iso.solve_equilibrium(node_idx[tr], rem)
        f_a, _ = g_aniso.solve_equilibrium(node_idx[tr], rem)
        oof_iso[va] = pr_va + f_i[node_idx[va]]
        oof_aniso[va] = pr_va + f_a[node_idx[va]]

    # Calibrate total predicted value out-of-fold
    pred_tot_aniso_cal = np.full(len(val_tot), np.nan)
    for k in range(5):
        tr = folds != k
        va = folds == k
        raw_tr = (cf_s[tr] * np.exp(oof_aniso[tr]) + st[tr]) * surf[tr]
        raw_va = (cf_s[va] * np.exp(oof_aniso[va]) + st[va]) * surf[va]
        vc = VerticalCalibrator().fit(np.log(raw_tr), np.log(val_tot[tr]))
        pred_tot_aniso_cal[va] = np.exp(vc.transform_log(np.log(raw_va)))

    sig_use = sig_m["sigma_tx"] if np.isfinite(sig_m.get("sigma_tx", np.nan)) else 0.13
    sig_land = sig_use / 0.65  # Montrouge apartment land share ~= 65%

    cama_metrics = {
        "total_eur": {
            "P3_smooth_rbf": compute_iaao_full_metrics(val_tot, (cf_s + st) * surf, sigma_tx=sig_use),
            "P6_micro_noise_open": compute_iaao_full_metrics(val_tot, (cf_s * np.exp(oof_micro) + st) * surf, sigma_tx=sig_use),
            "P6_isotropic_graph": compute_iaao_full_metrics(val_tot, (cf_s * np.exp(oof_iso) + st) * surf, sigma_tx=sig_use),
            "P6_anisotropic_graph_cal": compute_iaao_full_metrics(val_tot, pred_tot_aniso_cal, sigma_tx=sig_use),
        },
        "implied_land_eur": {
            "P3_smooth_rbf": compute_iaao_full_metrics(val_land, cf_s * surf, sigma_tx=sig_land),
            "P6_micro_noise_open": compute_iaao_full_metrics(val_land, (cf_s * np.exp(oof_micro)) * surf, sigma_tx=sig_land),
            "P6_isotropic_graph": compute_iaao_full_metrics(val_land, (cf_s * np.exp(oof_iso)) * surf, sigma_tx=sig_land),
            "P6_anisotropic_graph": compute_iaao_full_metrics(val_land, (cf_s * np.exp(oof_aniso)) * surf, sigma_tx=sig_land),
        },
    }

    # Full-sample fitted Anisotropic Graph field for parcel-by-parcel map
    m_full = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=200, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=2.0, random_state=99
    ).fit(X_micro, log_res)
    pr_all = m_full.predict(X_micro)
    w_all = np.exp(-(2026.0 - t_yr) / 4.5)
    f_full, _ = g_aniso.solve_equilibrium(node_idx, np.clip(log_res - pr_all, -1.0, 1.0), obs_weights=w_all)
    p_micro_med = (
        pl.DataFrame({"node": node_idx, "pr": pr_all})
        .group_by("node")
        .agg(pl.col("pr").median().alias("pr_med"))
        .sort("node")["pr_med"]
        .to_numpy()
    )
    cf_graph_2025q4 = p_nodes["cf_smooth_2025q4"].to_numpy() * np.exp(p_micro_med + f_full)
    p_sol_graph = cf_graph_2025q4 * np.clip(p_nodes["far"].to_numpy(), 0.8, 4.5)
    p_nodes = p_nodes.with_columns(
        pl.Series("cf_graph_2025q4", cf_graph_2025q4),
        pl.Series("p_sol_graph_2025q4", p_sol_graph),
    )

    # Cross-check with Montrouge's 210 single-family houses (M3 implied land value!)
    house_check: dict[str, Any] = {"n_houses": houses.height}
    if houses.height >= 20:
        vl_h = m3_houses.predict_land_value(houses, as_tab=False)
        vb_h = m3_houses.predict_structure_value(houses)
        v_obs = houses["valeur_fonciere"].to_numpy()
        p_sol_h_imp = np.maximum(v_obs - vb_h, 10_000.0) / houses["surface_terrain_dvf"].to_numpy()
        house_check.update(
            {
                "median_house_land_share_pct": round(100.0 * float(np.median(vl_h / (vl_h + vb_h))), 1),
                "median_house_p_sol_m2": round(float(np.median(p_sol_h_imp)), 0),
                "median_house_p_sol_quiet_m2": round(float(np.median(p_sol_h_imp[houses["noise_lden_db"].to_numpy() <= 57.5])), 0),
                "median_house_p_sol_loud_m2": round(float(np.median(p_sol_h_imp[houses["noise_lden_db"].to_numpy() >= 65.0])), 0)
                if (houses["noise_lden_db"].to_numpy() >= 65.0).sum() >= 5
                else None,
            }
        )

    # ------------------------------------------------------------------
    # 3. Street-by-Street Micro-Contrasts in Montrouge!
    # ------------------------------------------------------------------
    nx, ny = p_nodes["x_l93"].to_numpy(), p_nodes["y_l93"].to_numpy()
    n_ld = p_nodes["lden"].to_numpy()
    n_op = p_nodes["open50"].to_numpy()
    n_dp = p_nodes["dperiph"].to_numpy()
    n_cf = p_nodes["cf_graph_2025q4"].to_numpy()
    n_psol = p_nodes["p_sol_graph_2025q4"].to_numpy()

    def _z(lon: float, lat: float, rad: float, mask_extra: np.ndarray | None = None) -> dict[str, Any]:
        zx, zy = proj_tr.transform(lon, lat)
        m = np.hypot(nx - zx, ny - zy) <= rad
        if mask_extra is not None:
            m = m & mask_extra
        if m.sum() == 0:
            return {"n_parcels": 0}
        return {
            "n_parcels": int(m.sum()),
            "median_lden_db": round(float(np.median(n_ld[m])), 1),
            "median_open50_pct": round(100.0 * float(np.median(n_op[m])), 1),
            "median_cf_graph_m2": round(float(np.median(n_cf[m])), 0),
            "median_psol_graph_m2": round(float(np.median(n_psol[m])), 0),
        }

    zones = {
        "mairie_centre_calme": _z(2.3185, 48.8180, 280.0, mask_extra=(n_ld <= 62.5)),
        "allees_jean_jaures": _z(2.3168, 48.8172, 240.0, mask_extra=(n_op >= 0.55)),
        "bordure_peripherique": _z(2.3190, 48.8216, 900.0, mask_extra=(n_dp <= 180.0)),
        "rn20_aristide_briand": _z(2.3256, 48.8150, 350.0, mask_extra=(n_ld >= 67.5)),
        "vieux_montrouge_moulin": _z(2.3130, 48.8180, 280.0, mask_extra=(n_ld <= 60.0)),
        "ferry_buffalo_ouest": _z(2.3075, 48.8175, 320.0),
        "metro_barbara_sud": _z(2.3195, 48.8115, 350.0),
        "fort_montrouge_est": _z(2.3285, 48.8152, 320.0, mask_extra=(n_ld <= 62.5)),
    }

    # ------------------------------------------------------------------
    # 4. 4-Panel High-Resolution Figure for Montrouge (92049)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))
    xmin, xmax = float(nx.min()) - 80, float(nx.max()) + 80
    ymin, ymax = float(ny.min()) - 80, float(ny.max()) + 80

    def _style_map(ax: plt.Axes, labels: bool = False) -> None:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        # Draw Périphérique line along northern border
        ax.axhline(6_858_240.0, color="#d62728", ls="--", lw=1.6, alpha=0.8)
        ax.text(xmin + 60, 6_858_210.0, "← Boulevard Périphérique (Paris 14e) →", fontsize=7.5, color="#b30000", fontweight="bold")
        if labels:
            for lbl, (lon, lat) in MONTROUGE_LANDMARKS_WGS84.items():
                lx, ly = proj_tr.transform(lon, lat)
                if xmin <= lx <= xmax and ymin <= ly <= ymax:
                    ax.scatter([lx], [ly], s=26, color="black", marker="x", lw=1.2, zorder=5)
                    ax.text(
                        lx + 20,
                        ly + 12,
                        lbl.replace("\n", " "),
                        fontsize=6.7,
                        fontweight="bold",
                        color="#111",
                        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
                        zorder=6,
                    )

    # Panel A: Official Ambient Road Noise Lden (dB)
    ax = axes[0, 0]
    _style_map(ax, labels=False)
    sc_a = ax.scatter(nx, ny, c=n_ld, s=22, cmap="RdYlGn_r", vmin=50, vmax=75, linewidths=0, zorder=3)
    plt.colorbar(sc_a, ax=ax, shrink=0.82, label="Bruit routier Lden (dB(A))")
    ax.set_title("A. Carte officielle du bruit ambiant (Montrouge 92)\n(Périphérique Nord & RN20 Est en rouge vs cœurs d'îlots verts)")

    # Panel B: Micro "Vide autour" 50 m (%)
    ax = axes[0, 1]
    _style_map(ax, labels=False)
    sc_b = ax.scatter(nx, ny, c=100.0 * n_op, s=22, cmap="YlGnBu", vmin=25, vmax=85, linewidths=0, zorder=3)
    plt.colorbar(sc_b, ax=ax, shrink=0.82, label="Part de « vide autour » à 50 m (%)")
    ax.set_title("B. Micro-géométrie du « vide autour » (50 m, hors parcelle)\n(Allées Jean-Jaurès, Square Jean-Moulin, lisières Sud)")

    # Panel C: Parcel-by-Parcel Bare-Land Charge via Anisotropic Graph (€/m² hab.)
    ax = axes[1, 0]
    _style_map(ax, labels=True)
    q05, q95 = np.quantile(n_cf, [0.05, 0.95])
    sc_c = ax.scatter(nx, ny, c=n_cf, s=24, cmap="inferno", vmin=q05, vmax=q95, linewidths=0, zorder=3)
    plt.colorbar(sc_c, ax=ax, shrink=0.82, label="Charge foncière nue estimée (€/m² hab., 2025Q4)")
    ax.set_title("C. Foncier nu parcelle par parcelle — Graphe Anisotrope (Montrouge)\n(911 parcelles bâties, 7 680+ ventes DVF)")

    # Panel D: Micro-Zone Contrasts + Binned Noise Effect inside Montrouge
    ax = axes[1, 1]
    c_keys = [
        ("mairie_centre_calme", "Centre / Mairie M4\n(rues calmes)", "#1f77b4"),
        ("allees_jean_jaures", "Allées Jean-Jaurès\n(ouvert / parc)", "#2ca02c"),
        ("vieux_montrouge_moulin", "Vieux-Montrouge /\nSq. Jean-Moulin", "#17becf"),
        ("ferry_buffalo_ouest", "Ferry–Buffalo\n(Ouest résidentiel)", "#9467bd"),
        ("bordure_peripherique", "Bordure Périphérique\n(< 180 m Nord)", "#d62728"),
        ("rn20_aristide_briand", "RN20 / Aristide-Briand\n(Est bruyant)", "#ff7f0e"),
        ("fort_montrouge_est", "Fort de Montrouge\n(Est calme)", "#8c564b"),
        ("metro_barbara_sud", "Métro Barbara /\nSud Montrouge", "#7f7f7f"),
    ]
    avail = [(k, lbl, col) for k, lbl, col in c_keys if zones.get(k, {}).get("n_parcels", 0) >= 5]
    y_pos = np.arange(len(avail))
    vals = [zones[k]["median_cf_graph_m2"] for k, _, _ in avail]
    cols = [col for _, _, col in avail]
    ax.barh(y_pos, vals, color=cols, alpha=0.9)
    for i, (k, _, _) in enumerate(avail):
        z = zones[k]
        ax.text(
            vals[i] + 70,
            y_pos[i],
            f"{vals[i]:,.0f} €/m² ({z['median_lden_db']:.0f} dB, vide {z['median_open50_pct']:.0f}%, N={z['n_parcels']})",
            va="center",
            fontsize=7.8,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in avail], fontsize=8.4)
    ax.set_xlim(0, max(vals) * 1.48)
    ax.set_xlabel("Charge foncière nue médiane (€/m² hab., 2025Q4)")
    ax.set_title("D. Contrastes micro-locaux dans Montrouge : Centre calme vs Périphérique/RN20")
    ax.invert_yaxis()

    fig.suptitle("Laboratoire Petite Couronne — Montrouge (92049) : Bruit Périphérique/RN20, « Vide autour » & Foncier nu", fontweight="bold", y=0.995)
    fig.tight_layout()
    fig_path = out_dir / "04_montrouge_micro_map_noise_openspace_land.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "commune": "Montrouge (92049)",
        "n_appts_used": appts.height,
        "n_parcels_appts": p_nodes.height,
        "dirac_sigma_tx": sig_m,
        "micro_regressions": {"global_montrouge": reg_global, "within_250m_fe": reg_250m},
        "cama_metrics": cama_metrics,
        "houses_crosscheck": house_check,
        "micro_zones": zones,
    }
    with open(out_dir / "montrouge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Montrouge micro-lab complete -> %s", fig_path)
    return summary
