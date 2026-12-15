"""Phase 3 Pillar 3: Full Île-de-France Residential LVT Fiscal & Redistributive Simulation.

Evaluates the fitted land-structure models (`M3JointLandModel` for single-family houses,
`ApartmentBuilderModel` for multi-family buildings) on the **entire IDF residential stock**
(~1.4M residential parcels, ~5.5M dwellings from BDNB + Cadastre + Filosofi 200m + GPU PLU),
NOT just the transacted DVF sample:
1. Computes total residential property wealth V_total, total bare land wealth V_L (in Bn EUR),
   and aggregate Land Share by department, ring, and housing type.
2. Simulates a revenue-neutral shift from a uniform property value tax (on V_total) to a pure
   Land Value Tax (on V_L), computing required statutory LVT rates both pre-capitalization and
   post-capitalization (using the Phase 2 empirical ECB semi-elasticity and perpetuity bounds).
3. Quantifies winners and losers across territories (Paris / Petite / Grande Couronne),
   housing typologies (houses vs apartments), and Filosofi 200m income deciles (D1 -> D10).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import brentq

from lvt_idf.config import ProjectConfig
from lvt_idf.data.build_analytical_panel import (
    _attach_filosofi_200m,
    _compute_rail_features,
)
from lvt_idf.models.phase2_joint import M3JointLandModel
from lvt_idf.models.phase3_apartments import ApartmentBuilderModel

logger = logging.getLogger(__name__)


def build_idf_residential_stock(
    cfg: ProjectConfig,
    alpha_hab_by_ring: dict[str, float],
) -> pl.DataFrame:
    """Assemble the complete IDF residential parcel stock (BDNB + Cadastre + IDFM + Filosofi)."""
    interim = cfg.path("interim")

    bdnb = pl.read_parquet(
        interim / "bdnb_idf_parcelles.parquet",
        columns=[
            "id_parcelle",
            "batiment_groupe_id",
            "bdnb_nb_log_bg",
            "bdnb_emprise_bg_m2",
            "bdnb_nb_niveau",
            "bdnb_hauteur_mean",
            "bdnb_usage",
            "bdnb_mat_mur",
            "bdnb_bati_patrimonial",
            "annee_construction_best",
            "dpe_classe_energie",
            "dpe_surface_hab_immeuble",
        ],
    )
    cad = pl.read_parquet(
        interim / "cadastre_idf_parcelles.parquet",
        columns=[
            "id_parcelle",
            "code_departement",
            "code_commune",
            "surface_cadastrale",
            "compacite",
            "x_l93",
            "y_l93",
            "dist_cbd_km",
        ],
    )

    ring_map = {}
    for ring_name, deps in cfg.rings.items():
        for d in deps:
            ring_map[d] = ring_name

    # Deduplicate to unique `batiment_groupe_id` (aggregating total cadastral area across
    # constituent parcels so multi-parcel collective buildings are NEVER double-counted;
    # total dwellings reconcile directly with INSEE RP ~5.9M in IDF and ~1.38M in Paris!).
    bg_joined = (
        bdnb.join(cad, on="id_parcelle", how="inner")
        .filter(
            (pl.col("bdnb_nb_log_bg").is_not_null())
            & (pl.col("bdnb_nb_log_bg") >= 1.0)
            & pl.col("surface_cadastrale").is_not_null()
            & (pl.col("surface_cadastrale") >= 20.0)
            & pl.col("x_l93").is_not_null()
        )
    )
    stock = (
        bg_joined.group_by("batiment_groupe_id")
        .agg(
            pl.col("id_parcelle").first(),
            pl.col("code_departement").first(),
            pl.col("code_commune").first(),
            pl.col("surface_cadastrale").sum().clip(25.0, 50000.0).alias("surface_cadastrale"),
            pl.col("compacite").mean(),
            pl.col("x_l93").mean(),
            pl.col("y_l93").mean(),
            pl.col("dist_cbd_km").mean(),
            pl.col("bdnb_nb_log_bg").first().alias("bdnb_nb_log_parcelle"),
            pl.col("bdnb_emprise_bg_m2").first().alias("bdnb_emprise_totale_m2"),
            pl.col("bdnb_nb_niveau").first(),
            pl.col("bdnb_hauteur_mean").first(),
            pl.col("bdnb_usage").first(),
            pl.col("bdnb_mat_mur").first(),
            pl.col("bdnb_bati_patrimonial").first(),
            pl.col("annee_construction_best").first(),
            pl.col("dpe_classe_energie").first(),
            pl.col("dpe_surface_hab_immeuble").first(),
        )
        .with_columns(
            pl.col("code_departement").replace(ring_map).alias("couronne"),
            pl.when(pl.col("dpe_classe_energie").is_in(["A", "B", "C", "D", "E", "F", "G"]))
            .then(pl.col("dpe_classe_energie"))
            .otherwise(None)
            .alias("dpe_classe_clean"),
            pl.lit(2025).cast(pl.Int32).alias("annee"),
            pl.lit(4).cast(pl.Int32).alias("trimestre"),
            pl.lit(True).alias("is_mono_parcelle"),
            pl.lit(False).alias("has_dependance"),
            pl.lit("U").alias("plu_typezone"),
            pl.lit(1.22).alias("bt01_idx_2020"),  # Late-2025 BT01 / 2020 baseline
            pl.lit(0.0).alias("fr_mortgage_lag4m_c2020"),  # Rate-neutral 2020 financing baseline
        )
    )

    # Compute residential typology (house vs collective) & habitable floor area
    is_house_expr = (pl.col("bdnb_nb_log_parcelle") <= 1.5) & (
        pl.col("bdnb_usage").fill_null("").str.contains("individuel") | (pl.col("bdnb_nb_niveau").fill_null(2.0) <= 3.0)
    )
    alpha_expr = (
        pl.when(pl.col("couronne") == "paris")
        .then(pl.lit(alpha_hab_by_ring["paris"]))
        .when(pl.col("couronne") == "petite_couronne")
        .then(pl.lit(alpha_hab_by_ring["petite_couronne"]))
        .otherwise(pl.lit(alpha_hab_by_ring["grande_couronne"]))
    )

    stock = stock.with_columns(
        pl.when(is_house_expr).then(pl.lit("maison")).otherwise(pl.lit("collectif")).alias("stock_type"),
        pl.col("surface_cadastrale").clip(50.0, 20000.0).alias("surface_terrain_dvf"),
    ).with_columns(
        # Habitable floor area per parcel
        pl.when(pl.col("stock_type") == "maison")
        .then(
            (0.75 * pl.col("bdnb_emprise_totale_m2").fill_null(80.0) * pl.col("bdnb_nb_niveau").fill_null(1.5).clip(1.0, 3.0))
            .clip(35.0, 350.0)
        )
        .when(
            pl.col("dpe_surface_hab_immeuble").is_not_null()
            & (pl.col("dpe_surface_hab_immeuble") >= 80.0)
            & (pl.col("dpe_surface_hab_immeuble") <= 50000.0)
        )
        .then(pl.col("dpe_surface_hab_immeuble"))
        .otherwise(
            (
                alpha_expr
                * pl.col("bdnb_emprise_totale_m2").fill_null(200.0)
                * pl.col("bdnb_nb_niveau").fill_null(4.0).clip(1.0, 30.0)
            ).clip(60.0, 40000.0)
        )
        .alias("sdp_hab_parcelle"),
    ).with_columns(
        pl.col("sdp_hab_parcelle").alias("surface_bati_maison"),
        (pl.col("sdp_hab_parcelle") / pl.col("bdnb_nb_log_parcelle").clip(1.0, 500.0))
        .clip(18.0, 200.0)
        .alias("surface_bati_appartement"),
        pl.when(pl.col("stock_type") == "maison")
        .then((pl.col("sdp_hab_parcelle") / 22.0).round().clip(2, 10).cast(pl.Int32))
        .otherwise((pl.col("sdp_hab_parcelle") / pl.col("bdnb_nb_log_parcelle").clip(1.0, 500.0) / 22.0).round().clip(1, 6).cast(pl.Int32))
        .alias("nb_pieces"),
    )

    # Attach IDFM rail distances & Filosofi 200m income
    gares = pl.read_parquet(interim / "idfm_gares.parquet")
    rail = _compute_rail_features(stock["x_l93"].to_numpy(), stock["y_l93"].to_numpy(), gares)
    stock = stock.with_columns(
        pl.Series("dist_metro_m", rail["dist_metro_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("dist_rer_train_m", rail["dist_rer_train_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("dist_rail_heavy_m", rail["dist_rail_heavy_m"], dtype=pl.Float64).fill_nan(None),
        pl.Series("n_rail_1km", rail["n_rail_1km"], dtype=pl.Int32),
    )

    filo = pl.read_parquet(interim / "filosofi_idf_200m.parquet")
    stock = _attach_filosofi_200m(stock, filo)

    logger.info(
        "Full IDF residential stock assembled: %s parcels (%s houses, %s collective buildings; %.2fM dwellings)",
        f"{stock.height:,}",
        f"{stock.filter(pl.col('stock_type') == 'maison').height:,}",
        f"{stock.filter(pl.col('stock_type') == 'collectif').height:,}",
        float(stock["bdnb_nb_log_parcelle"].sum()) / 1e6,
    )
    return stock


def _solve_post_cap_rate(
    target_rev: float,
    total_vl_pre: float,
    eta_mir: float,
    r_eff: float = 0.035,
) -> dict[str, float]:
    """Solve revenue-neutral statutory LVT rates before and after land value capitalization."""
    tau_static = target_rev / total_vl_pre

    # Empirical ECB semi-elasticity capitalization: tau * V_pre * exp(eta_mir * 100 * tau) = R
    # Note: eta_mir is negative (e.g., -0.0515 per +1pp = +0.01)
    def f_emp(tau: float) -> float:
        return tau * total_vl_pre * float(np.exp(min(eta_mir, 0.0) * 100.0 * tau)) - target_rev

    tau_emp = float(brentq(f_emp, 1e-6, 0.15))

    # Perpetuity steady-state capitalization: tau * (r_eff / (r_eff + tau)) * V_pre = R
    # Closed form: tau = R * r_eff / (r_eff * V_pre - R)
    denom = r_eff * total_vl_pre - target_rev
    tau_perp = float((target_rev * r_eff) / denom) if denom > 0 else np.nan

    return {
        "tau_static_pct": 100.0 * tau_static,
        "tau_post_cap_empirical_pct": 100.0 * tau_emp,
        "tau_post_cap_perpetuity_pct": 100.0 * tau_perp,
    }


def run_idf_lvt_simulation(
    cfg: ProjectConfig,
    m3_houses: M3JointLandModel,
    m_appts: ApartmentBuilderModel,
    alpha_hab_by_ring: dict[str, float],
    eta_mir: float = -0.0515,
    target_revenue_eur: float = 10_000_000_000.0,  # 10 Bn EUR/yr regional residential benchmark
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Valuate all ~1.4M residential parcels in IDF and simulate a revenue-neutral LVT tax shift."""
    stock = build_idf_residential_stock(cfg, alpha_hab_by_ring)

    # Evaluate in chunks to keep Mac RAM usage super low
    houses_s = stock.filter(pl.col("stock_type") == "maison")
    coll_s = stock.filter(pl.col("stock_type") == "collectif")

    def _predict_houses_chunked(df_h: pl.DataFrame, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
        vl_list, vb_list = [], []
        for start in range(0, df_h.height, chunk):
            sub = df_h.slice(start, chunk)
            # Predict at 2025Q4 baseline
            vl = m3_houses.predict_land_value(sub, as_tab=False)
            vb = m3_houses.predict_structure_value(sub)
            vl_list.append(vl)
            vb_list.append(vb)
        return np.concatenate(vl_list), np.concatenate(vb_list)

    def _predict_coll_chunked(df_c: pl.DataFrame, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
        vl_list, vb_list = [], []
        for start in range(0, df_c.height, chunk):
            sub = df_c.slice(start, chunk)
            cf_m2 = m_appts.predict_charge_fonciere_m2(sub, override_quarter="2025Q4", zero_rate_interaction=True)
            st_m2 = m_appts.predict_structure_m2(sub)
            sdp = sub["sdp_hab_parcelle"].to_numpy()
            vl_list.append(cf_m2 * sdp)
            vb_list.append(st_m2 * sdp)
        return np.concatenate(vl_list), np.concatenate(vb_list)

    logger.info("Valuating %s single-family residential parcels across IDF...", f"{houses_s.height:,}")
    vl_h, vb_h = _predict_houses_chunked(houses_s)
    houses_val = houses_s.with_columns(
        pl.Series("val_foncier_eur", vl_h),
        pl.Series("val_bati_eur", vb_h),
    )

    logger.info("Valuating %s multi-family residential parcels across IDF...", f"{coll_s.height:,}")
    vl_c, vb_c = _predict_coll_chunked(coll_s)
    coll_val = coll_s.with_columns(
        pl.Series("val_foncier_eur", vl_c),
        pl.Series("val_bati_eur", vb_c),
    )

    # Concatenate full valuated residential stock
    val_stock = pl.concat([houses_val, coll_val], how="vertical").with_columns(
        (pl.col("val_foncier_eur") + pl.col("val_bati_eur")).alias("val_totale_eur"),
    ).with_columns(
        (pl.col("val_foncier_eur") / pl.col("val_totale_eur")).alias("land_share"),
        (pl.col("val_foncier_eur") / pl.col("surface_cadastrale")).alias("p_sol_eur_m2"),
        (pl.col("val_foncier_eur") / pl.col("bdnb_nb_log_parcelle")).alias("val_foncier_par_log"),
        (pl.col("val_totale_eur") / pl.col("bdnb_nb_log_parcelle")).alias("val_totale_par_log"),
    )

    tot_vl = float(val_stock["val_foncier_eur"].sum())
    tot_vb = float(val_stock["val_bati_eur"].sum())
    tot_v = float(val_stock["val_totale_eur"].sum())
    agg_land_share = tot_vl / tot_v

    # Revenue-neutral tax rates (raising `target_revenue_eur`, e.g., 10 Bn EUR/yr)
    tau_prop = target_revenue_eur / tot_v
    rates_lvt = _solve_post_cap_rate(target_revenue_eur, tot_vl, eta_mir=eta_mir)
    tau_lvt_static = rates_lvt["tau_static_pct"] / 100.0

    # Parcel-level tax bill under Uniform Property Tax vs Pure LVT (and % change!)
    # Notice: relative change `(tax_lvt / tax_prop - 1) = (land_share / agg_land_share - 1)` is
    # invariant to the target revenue level!
    val_stock = val_stock.with_columns(
        (pl.col("val_totale_eur") * tau_prop).alias("tax_prop_eur"),
        (pl.col("val_foncier_eur") * tau_lvt_static).alias("tax_lvt_eur"),
        (100.0 * (pl.col("land_share") / agg_land_share - 1.0)).alias("tax_change_pct"),
    ).with_columns(
        (pl.col("tax_lvt_eur") / pl.col("bdnb_nb_log_parcelle")).alias("tax_lvt_par_log"),
        (pl.col("tax_prop_eur") / pl.col("bdnb_nb_log_parcelle")).alias("tax_prop_par_log"),
    )

    # 1. Summary by department
    dep_order = ["75", "92", "93", "94", "78", "91", "95", "77"]
    by_dep = []
    for dep in dep_order:
        s = val_stock.filter(pl.col("code_departement") == dep)
        vl_d = float(s["val_foncier_eur"].sum())
        vt_d = float(s["val_totale_eur"].sum())
        ls_d = vl_d / vt_d
        n_log_d = float(s["bdnb_nb_log_parcelle"].sum())
        by_dep.append(
            {
                "dep": dep,
                "n_parcelles": int(s.height),
                "n_logements": round(n_log_d),
                "val_totale_md_eur": vt_d / 1e9,
                "val_foncier_md_eur": vl_d / 1e9,
                "land_share_pct": 100.0 * ls_d,
                "p_sol_med_eur_m2": float(s["p_sol_eur_m2"].median()),
                "lvt_vs_prop_shift_pct": 100.0 * (ls_d / agg_land_share - 1.0),
                "lvt_par_log_eur": (vl_d * tau_lvt_static) / n_log_d,
            }
        )

    # 2. Summary by Ring × Typology (6 cells: Paris/PC/GC × Maison/Collectif)
    by_ring_type = []
    for ring in ("paris", "petite_couronne", "grande_couronne"):
        for stype in ("maison", "collectif"):
            s = val_stock.filter((pl.col("couronne") == ring) & (pl.col("stock_type") == stype))
            if s.height < 100:
                continue
            vl_s = float(s["val_foncier_eur"].sum())
            vt_s = float(s["val_totale_eur"].sum())
            n_log_s = float(s["bdnb_nb_log_parcelle"].sum())
            ls_s = vl_s / vt_s
            by_ring_type.append(
                {
                    "group": f"{ring}_{stype}",
                    "n_parcelles": int(s.height),
                    "n_logements": round(n_log_s),
                    "val_foncier_md_eur": vl_s / 1e9,
                    "land_share_pct": 100.0 * ls_s,
                    "lvt_vs_prop_shift_pct": 100.0 * (ls_s / agg_land_share - 1.0),
                    "tax_prop_par_log_eur": (vt_s * tau_prop) / n_log_s,
                    "tax_lvt_par_log_eur": (vl_s * tau_lvt_static) / n_log_s,
                }
            )

    # 3. Distributional incidence across Filosofi 200m income deciles (dwelling-weighted!)
    inc_valid = val_stock.filter(pl.col("filo_rev_moy_ind").is_not_null())
    q_edges = np.quantile(inc_valid["filo_rev_moy_ind"].to_numpy(), np.linspace(0.0, 1.0, 11))
    rev_arr = inc_valid["filo_rev_moy_ind"].to_numpy()
    deciles = np.clip(np.searchsorted(q_edges[1:-1], rev_arr, side="right") + 1, 1, 10)
    inc_valid = inc_valid.with_columns(pl.Series("income_decile", deciles, dtype=pl.Int32))

    by_decile = []
    for d in range(1, 11):
        s = inc_valid.filter(pl.col("income_decile") == d)
        vl_d = float(s["val_foncier_eur"].sum())
        vt_d = float(s["val_totale_eur"].sum())
        n_log_d = float(s["bdnb_nb_log_parcelle"].sum())
        ls_d = vl_d / vt_d
        by_decile.append(
            {
                "decile": d,
                "rev_med_eur": float(s["filo_rev_moy_ind"].median()),
                "n_logements": round(n_log_d),
                "land_share_pct": 100.0 * ls_d,
                "lvt_vs_prop_shift_pct": 100.0 * (ls_d / agg_land_share - 1.0),
                "tax_prop_par_log_eur": (vt_d * tau_prop) / n_log_d,
                "tax_lvt_par_log_eur": (vl_d * tau_lvt_static) / n_log_d,
                "share_maisons_pct": 100.0 * float((s["stock_type"] == "maison").mean()),
            }
        )

    summary = {
        "idf_totals": {
            "n_parcelles": int(val_stock.height),
            "n_logements": round(float(val_stock["bdnb_nb_log_parcelle"].sum())),
            "val_totale_md_eur": tot_v / 1e9,
            "val_foncier_md_eur": tot_vl / 1e9,
            "val_bati_md_eur": tot_vb / 1e9,
            "aggregate_land_share_pct": 100.0 * agg_land_share,
            "target_revenue_md_eur": target_revenue_eur / 1e9,
            "tau_uniform_prop_pct": 100.0 * tau_prop,
            **rates_lvt,
        },
        "by_dep": by_dep,
        "by_ring_type": by_ring_type,
        "by_income_decile": by_decile,
    }
    logger.info(
        "IDF Residential Stock Valuation: Total=%.0f Md€ | Bare Land=%.0f Md€ (Land Share=%.1f%%) | 10 Md€ LVT rate=%.2f%% static / %.2f%% emp. cap / %.2f%% perp.",
        tot_v / 1e9,
        tot_vl / 1e9,
        100.0 * agg_land_share,
        rates_lvt["tau_static_pct"],
        rates_lvt["tau_post_cap_empirical_pct"],
        rates_lvt["tau_post_cap_perpetuity_pct"],
    )
    return val_stock, summary
