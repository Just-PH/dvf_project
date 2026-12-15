"""Phase 3 Pillar 1: Open-data PLU buildability proxies (from BDNB) & realistic CAMA CV evaluation.

Tests two key referee questions from Phase 2:
1. Buildability proxies: aggregating BDNB building heights, floor counts, and effective FAR
   at both the PLU sub-zone level `(code_commune, plu_libelle)` and immediate 250 m neighborhood
   separates detached-house zones (R+1) from developer/collective zones (R+5/R+8) without parsing PDFs.
2. Realistic CAMA validation regimes: compares IAAO metrics (MdAPE, COD, PRD, PRB) across:
   - Regime A: Strict 5 km spatial block CV (missing entire municipalities — hardest stress test)
   - Regime B: Fine 1 km spatial block CV (missing neighborhoods)
   - Regime C: Out-of-time temporal CV (train 2014-2023 -> test 2024-2026 S1 — actual DGFiP CAMA roll!)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from lvt_idf.models.phase1_baselines import compute_iaao_metrics
from lvt_idf.models.phase2_joint import M3JointLandModel

logger = logging.getLogger(__name__)


def build_buildability_proxies(
    panel: pl.DataFrame,
    bdnb_path,
    cadastre_path,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute local 250 m & PLU sub-zone buildability proxies (FAR p90, height p90, floors p90).

    Uses the full 1.86 M IDF BDNB building stock joined to Cadastre areas, ensuring proxies
    reflect actual neighborhood/zone built capacity rather than only transacted parcels.
    """
    logger.info("Computing open-data buildability proxies from full IDF BDNB + Cadastre stock...")
    bdnb = pl.read_parquet(
        bdnb_path,
        columns=[
            "id_parcelle",
            "bdnb_emprise_totale_m2",
            "bdnb_nb_niveau",
            "bdnb_hauteur_mean",
            "bdnb_nb_log_parcelle",
        ],
    )
    cad = pl.read_parquet(
        cadastre_path,
        columns=["id_parcelle", "code_commune", "surface_cadastrale", "x_l93", "y_l93"],
    )

    stock = (
        bdnb.join(cad, on="id_parcelle", how="inner")
        .filter(pl.col("surface_cadastrale").is_not_null() & (pl.col("surface_cadastrale") >= 20.0))
        .with_columns(
            (pl.col("bdnb_emprise_totale_m2") / pl.col("surface_cadastrale")).clip(0.01, 1.0).alias("parcel_ces"),
            (
                (0.78 * pl.col("bdnb_emprise_totale_m2") * pl.col("bdnb_nb_niveau").clip(1.0, 35.0))
                / pl.col("surface_cadastrale")
            )
            .clip(0.02, 10.0)
            .alias("parcel_far_est"),
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("grid_250m_x"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("grid_250m_y"),
        )
    )

    # 250 m neighborhood buildability stats (available for EVERY parcel in IDF, including bare land!)
    grid250 = stock.group_by(["grid_250m_x", "grid_250m_y"]).agg(
        pl.col("parcel_far_est").quantile(0.90).alias("local250_far_p90"),
        pl.col("parcel_far_est").median().alias("local250_far_p50"),
        pl.col("bdnb_hauteur_mean").quantile(0.90).alias("local250_hauteur_p90"),
        pl.col("bdnb_nb_niveau").quantile(0.90).alias("local250_niveaux_p90"),
        pl.col("parcel_ces").quantile(0.90).alias("local250_ces_p90"),
        pl.col("bdnb_nb_log_parcelle").max().alias("local250_max_log"),
        pl.len().alias("local250_n_parcelles_baties"),
    )

    # PLU sub-zone `(code_commune, plu_libelle)` buildability stats computed from transacted built parcels
    plu_zone_stats = (
        panel.filter(
            pl.col("segment").is_in(["maison_simple", "appartement_simple"])
            & pl.col("plu_libelle").is_not_null()
            & pl.col("surface_cadastrale").is_not_null()
            & (pl.col("surface_cadastrale") >= 20.0)
            & pl.col("bdnb_emprise_totale_m2").is_not_null()
            & pl.col("bdnb_nb_niveau").is_not_null()
        )
        .with_columns(
            (
                (0.78 * pl.col("bdnb_emprise_totale_m2") * pl.col("bdnb_nb_niveau").clip(1.0, 35.0))
                / pl.col("surface_cadastrale")
            )
            .clip(0.02, 10.0)
            .alias("_far_eff")
        )
        .group_by(["code_commune", "plu_libelle"])
        .agg(
            pl.col("_far_eff").quantile(0.90).alias("pluzone_far_p90"),
            pl.col("bdnb_hauteur_mean").quantile(0.90).alias("pluzone_hauteur_p90"),
            pl.col("bdnb_nb_niveau").quantile(0.90).alias("pluzone_niveaux_p90"),
            pl.len().alias("pluzone_n_obs"),
        )
        .filter(pl.col("pluzone_n_obs") >= 5)
    )

    # Attach both proxies to panel
    drop_existing = [
        c
        for c in [
            "grid_250m_x",
            "grid_250m_y",
            "local250_far_p90",
            "local250_far_p50",
            "local250_hauteur_p90",
            "local250_niveaux_p90",
            "local250_ces_p90",
            "local250_max_log",
            "local250_n_parcelles_baties",
            "pluzone_far_p90",
            "pluzone_hauteur_p90",
            "pluzone_niveaux_p90",
            "pluzone_n_obs",
        ]
        if c in panel.columns
    ]
    if drop_existing:
        panel = panel.drop(drop_existing)

    panel_out = (
        panel.with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("grid_250m_x"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("grid_250m_y"),
        )
        .join(grid250, on=["grid_250m_x", "grid_250m_y"], how="left")
        .join(plu_zone_stats, on=["code_commune", "plu_libelle"], how="left")
    )

    cov_250 = 100.0 * float(panel_out["local250_far_p90"].is_not_null().mean())
    cov_plu = 100.0 * float(panel_out["pluzone_far_p90"].is_not_null().mean())
    logger.info("Buildability proxies attached: local250=%.1f%% | pluzone=%.1f%%", cov_250, cov_plu)
    return panel_out, grid250


def _assign_1km_folds(df: pl.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Deterministic 1 km Lambert-93 spatial block CV fold assignment."""
    gx = df["grid_1km_x"].fill_null(0).to_numpy()
    gy = df["grid_1km_y"].fill_null(0).to_numpy()
    # Deterministic spatial hash over 1 km block IDs
    return ((gx * 73856093) ^ (gy * 19349663)) % n_folds


def _gbdt_features(df: pl.DataFrame, include_buildability: bool = True) -> np.ndarray:
    plu_map = {"U": 0.0, "AUc": 1.0, "AUs": 2.0, "N": 3.0, "A": 4.0}
    plu_arr = np.array(
        [plu_map.get(v, 5.0) for v in df["plu_typezone"].fill_null("M").to_list()],
        dtype=np.float64,
    )
    cols = [
        df["x_l93"].to_numpy() / 1000.0,
        df["y_l93"].to_numpy() / 1000.0,
        df["dist_cbd_km"].to_numpy(),
        np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 1.0)),
        df["annee"].to_numpy() + (df["trimestre"].to_numpy() - 1) / 4.0,
        df["fr_mortgage_lag4m"].fill_null(1.5).to_numpy(),
        np.log1p(np.maximum(df["dist_rail_heavy_m"].fill_null(5000.0).to_numpy(), 0.0)),
        np.log1p(np.maximum(df["dist_metro_m"].fill_null(20000.0).to_numpy(), 0.0)),
        df["compacite"].fill_null(0.7).to_numpy(),
        plu_arr,
        df["is_mono_parcelle"].fill_null(True).cast(pl.Float64).to_numpy(),
    ]
    if include_buildability:
        cols.extend(
            [
                np.log1p(np.maximum(df["local250_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
                np.log1p(np.maximum(df["local250_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0)),
                df["local250_ces_p90"].fill_null(0.25).to_numpy(),
                np.log1p(np.maximum(df["pluzone_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
                np.log1p(np.maximum(df["pluzone_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0)),
                np.log1p(np.maximum(df["local250_max_log"].fill_null(1.0).to_numpy(), 0.0)),
            ]
        )
    return np.column_stack(cols)


def run_realistic_cama_evaluation(
    houses: pl.DataFrame,
    tabs: pl.DataFrame,
) -> dict[str, Any]:
    """Compare bare-land CAMA accuracy across 5 km CV, 1 km CV, and Temporal 2014-2023 -> 2024-2026."""
    y_t = tabs["valeur_fonciere"].to_numpy()
    rings_t = tabs["couronne"].to_numpy()
    folds_5km_t = tabs["cv_fold"].to_numpy()
    folds_1km_t = _assign_1km_folds(tabs)

    def _eval_gbdt_cv(folds: np.ndarray, include_buildability: bool) -> dict[str, Any]:
        X = _gbdt_features(tabs, include_buildability=include_buildability)
        oof = np.full(len(y_t), np.nan)
        for k in range(5):
            tr = folds != k
            va = folds == k
            m = HistGradientBoostingRegressor(
                max_iter=450,
                max_depth=9,
                learning_rate=0.04,
                min_samples_leaf=20,
                l2_regularization=1.5,
                random_state=42 + k,
            )
            m.fit(X[tr], np.log(y_t[tr]))
            oof[va] = np.exp(m.predict(X[va]))
        return {
            "all": compute_iaao_metrics(y_t, oof),
            "petite_couronne": compute_iaao_metrics(y_t[rings_t == "petite_couronne"], oof[rings_t == "petite_couronne"]),
            "grande_couronne": compute_iaao_metrics(y_t[rings_t == "grande_couronne"], oof[rings_t == "grande_couronne"]),
            "oof": oof,
        }

    # 1. 5 km Spatial CV (with vs without buildability proxies)
    res_5km_base = _eval_gbdt_cv(folds_5km_t, include_buildability=False)
    res_5km_build = _eval_gbdt_cv(folds_5km_t, include_buildability=True)

    # 2. 1 km Fine Spatial CV (with buildability proxies)
    res_1km_build = _eval_gbdt_cv(folds_1km_t, include_buildability=True)

    # 3. Temporal Out-of-Time CAMA Roll (Train 2014-2023 -> Test 2024-2026 S1)
    tr_t_mask = (tabs["annee"] <= 2023).to_numpy()
    va_t_mask = (tabs["annee"] >= 2024).to_numpy()
    tr_h = houses.filter(pl.col("annee") <= 2023)
    tr_t = tabs.filter(pl.col("annee") <= 2023)
    va_t = tabs.filter(pl.col("annee") >= 2024)

    # Temporal GBDT (with buildability proxies)
    X_all = _gbdt_features(tabs, include_buildability=True)
    m_temp_gbdt = HistGradientBoostingRegressor(
        max_iter=450,
        max_depth=9,
        learning_rate=0.04,
        min_samples_leaf=20,
        l2_regularization=1.5,
        random_state=42,
    ).fit(X_all[tr_t_mask], np.log(y_t[tr_t_mask]))
    pred_temp_gbdt = np.exp(m_temp_gbdt.predict(X_all[va_t_mask]))

    # Temporal M3 Joint (train 2014-2023 -> evaluate 2024-2026 using 2023Q4 level + rate interaction)
    m3_temp = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, allow_tab_shift=False).fit(tr_h, tr_t)
    # Override unseen 2024-2026 quarters to last observed quarter 2023Q4 while keeping live mortgage-rate interaction!
    X_va_l = m3_temp.land_design.transform(va_t, override_quarter="2023Q4", zero_rate_interaction=False)
    from lvt_idf.models.phase2_joint import lot_size_spline_basis

    B_va = lot_size_spline_basis(va_t["surface_terrain_dvf"].to_numpy())
    assert m3_temp.alpha_ is not None and m3_temp.gamma_t_ is not None
    pred_temp_m3 = np.exp(X_va_l @ m3_temp.alpha_ + B_va @ m3_temp.gamma_t_)

    # Also test a "Clean Detached-House TAB" filter (excluding developer mega-plots & micro-strips <200 m² or >2500 m²)
    clean_tab_va = (
        va_t_mask
        & (tabs["surface_terrain_dvf"] >= 200.0).to_numpy()
        & (tabs["surface_terrain_dvf"] <= 2000.0).to_numpy()
        & (tabs["local250_niveaux_p90"].fill_null(2.0) <= 3.5).to_numpy()
    )
    # Sub-mask inside va_t
    clean_sub_idx = clean_tab_va[va_t_mask]

    y_va = y_t[va_t_mask]
    r_va = rings_t[va_t_mask]

    out = {
        "cv_5km_base": {k: v for k, v in res_5km_base.items() if k != "oof"},
        "cv_5km_buildability": {k: v for k, v in res_5km_build.items() if k != "oof"},
        "cv_1km_buildability": {k: v for k, v in res_1km_build.items() if k != "oof"},
        "temporal_2024_2026_gbdt": {
            "all": compute_iaao_metrics(y_va, pred_temp_gbdt),
            "petite_couronne": compute_iaao_metrics(y_va[r_va == "petite_couronne"], pred_temp_gbdt[r_va == "petite_couronne"]),
            "grande_couronne": compute_iaao_metrics(y_va[r_va == "grande_couronne"], pred_temp_gbdt[r_va == "grande_couronne"]),
            "clean_residential_tab": compute_iaao_metrics(y_va[clean_sub_idx], pred_temp_gbdt[clean_sub_idx]),
        },
        "temporal_2024_2026_m3_joint": {
            "all": compute_iaao_metrics(y_va, pred_temp_m3),
            "petite_couronne": compute_iaao_metrics(y_va[r_va == "petite_couronne"], pred_temp_m3[r_va == "petite_couronne"]),
            "grande_couronne": compute_iaao_metrics(y_va[r_va == "grande_couronne"], pred_temp_m3[r_va == "grande_couronne"]),
            "clean_residential_tab": compute_iaao_metrics(y_va[clean_sub_idx], pred_temp_m3[clean_sub_idx]),
        },
    }

    for k in ["cv_5km_base", "cv_5km_buildability", "cv_1km_buildability", "temporal_2024_2026_gbdt", "temporal_2024_2026_m3_joint"]:
        m = out[k]["all"]
        pc = out[k]["petite_couronne"]
        gc = out[k]["grande_couronne"]
        logger.info(
            "CAMA [%s] -> All MdAPE=%.1f%% COD=%.1f%% PRD=%.3f | PC COD=%.1f%% | GC COD=%.1f%%",
            k,
            m["mdape_pct"],
            m["cod_pct"],
            m["prd"],
            pc["cod_pct"],
            gc["cod_pct"],
        )
    return out
