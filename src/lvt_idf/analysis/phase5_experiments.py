"""Phase 5 Orchestrator:
1. Enriches DVF (TAB + Houses) and the full IDF 250 m residential bare-land field with:
   - IDFM GTFS morning-peak rail travel times & frequency,
   - Sit@del2/3 official building & demolition permits (promoter TAB & urban teardowns),
   - DGAC Airport PEB noise polygons + IGN BDCARTO motorways & rivers,
   - DEPP public/private middle-school IPS (strictly Stage-2 explanatory!).
2. Runs Stage-1 CAMA improvement & urban teardown validation (zero social confounders).
3. Runs Stage-2 honest partial decomposition of land rent ("What is Land Value Made Of?")
   across Pure Bare Land (TAB) and the Full IDF Bare-Land Field (incl. Paris, by ring).
4. Generates publication-ready figures, summary JSON, and French academic report.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from lvt_idf.analysis.phase1_experiments import _prepare_samples
from lvt_idf.analysis.phase3_lvt_simulation import run_idf_lvt_simulation
from lvt_idf.analysis.phase5_land_rent_decomp import (
    evaluate_stage1_improvements,
    run_land_rent_decomposition,
)
from lvt_idf.config import ProjectConfig
from lvt_idf.data.enrich_phase5 import (
    attach_sitadel_flags_to_dvf,
    build_env_noise_idf,
    build_idfm_transit_times,
    build_ips_colleges_idf,
    build_sitadel_idf,
    compute_parcel_env_features,
    compute_parcel_ips_features,
    compute_parcel_transit_features,
)

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

BLOCK_LABELS = {
    "B1_transit": "B1. Transports & Emplois\n(GTFS Châtelet/Défense)",
    "B2_plu": "B2. Urbanisme & PLU\n(Zonage, FAR, Hauteur)",
    "B3_env_noise": "B3. Environnement & Bruit\n(PEB, Autoroutes, Risques)",
    "B4_people": "B4. « Les Gens »\n(IPS Collèges + Filosofi)",
}
BLOCK_COLORS = {
    "B1_transit": "#1f77b4",
    "B2_plu": "#2ca02c",
    "B3_env_noise": "#9467bd",
    "B4_people": "#d62728",
}


def _attach_spatial_p5_features(
    df: pl.DataFrame,
    stations_df: pl.DataFrame,
    peb_gdf: Any,
    hw_pts: np.ndarray,
    riv_pts: np.ndarray,
    ips_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach GTFS transit, DGAC PEB / IGN noise-river, and DEPP IPS columns to any DataFrame with x_l93, y_l93."""
    x = df["x_l93"].to_numpy()
    y = df["y_l93"].to_numpy()

    tr_feats = compute_parcel_transit_features(x, y, stations_df)
    env_feats = compute_parcel_env_features(x, y, peb_gdf, hw_pts, riv_pts)
    ips_feats = compute_parcel_ips_features(x, y, ips_df)

    new_cols = []
    for dct in (tr_feats, env_feats, ips_feats):
        for k, arr in dct.items():
            new_cols.append(pl.Series(k, arr))
    drop_cols = [s.name for s in new_cols if s.name in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)
    return df.with_columns(new_cols)


def _build_250m_idf_land_field(
    val_stock: pl.DataFrame,
    panel: pl.DataFrame,
    stations_df: pl.DataFrame,
    peb_gdf: Any,
    hw_pts: np.ndarray,
    riv_pts: np.ndarray,
    ips_df: pl.DataFrame,
) -> pl.DataFrame:
    """Aggregate the calibrated IDF residential bare-land stock to 250 m cells for Stage-2 decomposition."""
    # Compute 250 m summary from panel (for PLU, BDNB hazards, Filosofi, rail distances, buildability)
    panel_250 = (
        panel.filter(pl.col("x_l93").is_not_null() & pl.col("y_l93").is_not_null())
        .with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("grid_250m_x"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("grid_250m_y"),
        )
        .group_by(["grid_250m_x", "grid_250m_y"])
        .agg(
            pl.col("plu_typezone").drop_nulls().mode().first().alias("plu_typezone"),
            pl.col("local250_far_p90").median().alias("local250_far_p90"),
            pl.col("local250_hauteur_p90").median().alias("local250_hauteur_p90"),
            pl.col("local250_ces_p90").median().alias("local250_ces_p90"),
            pl.col("pluzone_far_p90").median().alias("pluzone_far_p90"),
            pl.col("pluzone_hauteur_p90").median().alias("pluzone_hauteur_p90"),
            pl.col("dist_rail_heavy_m").median().alias("dist_rail_heavy_m"),
            pl.col("dist_metro_m").median().alias("dist_metro_m"),
            pl.col("dist_cbd_km").median().alias("dist_cbd_km"),
            pl.col("risque_inondation_debord").drop_nulls().mode().first().alias("risque_inondation_debord"),
            pl.col("risque_argile").drop_nulls().mode().first().alias("risque_argile"),
            pl.col("bdnb_altitude_m").median().alias("bdnb_altitude_m"),
            pl.col("bdnb_contrainte_abf").cast(pl.Float64).mean().gt(0.5).alias("bdnb_contrainte_abf"),
            pl.col("distance_monument_historique").median().alias("distance_monument_historique"),
            pl.col("filo_rev_moy_ind").median().alias("filo_rev_moy_ind"),
            pl.col("filo_part_pauv").median().alias("filo_part_pauv"),
            pl.col("filo_part_log_soc").median().alias("filo_part_log_soc"),
            pl.col("filo_part_prop").median().alias("filo_part_prop"),
            pl.col("bdnb_is_qpv").cast(pl.Float64).mean().gt(0.3).alias("bdnb_is_qpv"),
        )
    )

    # Aggregate calibrated bare-land stock to 250 m cells
    stock_250 = (
        val_stock.with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("grid_250m_x"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("grid_250m_y"),
            pl.col("p_sol_eur_m2").alias("p_land_m2"),
        )
        .filter(pl.col("p_land_m2").is_between(15.0, 80000.0))
        .group_by(["grid_250m_x", "grid_250m_y"])
        .agg(
            pl.col("x_l93").mean().alias("x_l93"),
            pl.col("y_l93").mean().alias("y_l93"),
            pl.col("code_commune").mode().first().alias("code_commune"),
            pl.col("code_departement").mode().first().alias("code_departement"),
            pl.col("couronne").mode().first().alias("couronne"),
            pl.col("p_land_m2").median().alias("p_land_m2_med"),
            pl.col("bdnb_nb_log_parcelle").sum().alias("n_logements"),
            pl.len().alias("n_parcelles"),
        )
        .with_columns(pl.col("p_land_m2_med").log().alias("log_p_land_m2"))
        .join(panel_250, on=["grid_250m_x", "grid_250m_y"], how="inner")
    )

    logger.info("Built 250 m IDF residential land field: %d cells (covering %.2f M dwellings)", stock_250.height, float(stock_250["n_logements"].sum()) / 1e6)
    return _attach_spatial_p5_features(stock_250, stations_df, peb_gdf, hw_pts, riv_pts, ips_df)


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------


def _plot_stage1_cama_and_teardowns(
    stage1: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel A: CAMA COD & MdAPE across Stage-1 non-social specs (1 km CV & Temporal)
    ax = axes[0]
    spec_keys = [
        ("S0_phase3_baseline", "Phase 3\nBaseline"),
        ("S1_plus_gtfs_transit", "+ GTFS\nTemps réel"),
        ("S2_plus_gtfs_and_env_noise", "+ Bruit PEB\n& Risques"),
        ("S3_oracle_plus_sitadel_density", "Oracle\n(+Sit@del)"),
    ]
    x = np.arange(len(spec_keys))
    w = 0.25
    cod_1km = [stage1["cama_ablation"][k]["cv_1km"]["all"]["cod_pct"] for k, _ in spec_keys]
    cod_pc = [stage1["cama_ablation"][k]["cv_1km"]["petite_couronne"]["cod_pct"] for k, _ in spec_keys]
    cod_gc = [stage1["cama_ablation"][k]["cv_1km"]["grande_couronne"]["cod_pct"] for k, _ in spec_keys]

    ax.bar(x - w, cod_1km, w, color="#1f77b4", alpha=0.9, label="IDF entier (CV 1 km)")
    ax.bar(x, cod_gc, w, color="#2ca02c", alpha=0.88, label="Grande Couronne")
    ax.bar(x + w, cod_pc, w, color="#ff7f0e", alpha=0.88, label="Petite Couronne")
    ax.axhline(20.0, color="#d62728", ls="--", lw=1.2, label="Seuil IAAO (20 %)")
    for i in range(len(x)):
        ax.text(x[i] - w, cod_1km[i] + 1.0, f"{cod_1km[i]:.1f}", ha="center", fontsize=7.5)
        ax.text(x[i] + w, cod_pc[i] + 1.0, f"{cod_pc[i]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in spec_keys], fontsize=8.5)
    ax.set_ylim(0, max(cod_pc) * 1.18)
    ax.set_ylabel("COD IAAO (%) — plus bas = meilleur")
    ax.set_title("A. Apport des données physiques (0 variable sociale)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right", ncol=2)

    # Panel B: Promoter TAB vs Individual TAB median €/m² (Sit@del)
    ax = axes[1]
    diag = stage1["sitadel_tab_diagnostic"]
    rings_b = [("all_idf", "IDF entier"), ("grande_couronne", "Grande Couronne"), ("petite_couronne", "Petite Couronne")]
    xb = np.arange(len(rings_b))
    pm_ind = [diag[r]["median_pm2_indiv"] or 0.0 for r, _ in rings_b]
    pm_pro = [diag[r]["median_pm2_promoter"] or 0.0 for r, _ in rings_b]
    ax.bar(xb - 0.18, pm_ind, 0.35, color="#2ca02c", alpha=0.88, label="TAB Maison individuelle (1–2 log.)")
    ax.bar(xb + 0.18, pm_pro, 0.35, color="#d62728", alpha=0.88, label="TAB Promoteur (≥4 log. / collectif)")
    for i, (r, _) in enumerate(rings_b):
        ratio = diag[r].get("promoter_to_indiv_ratio")
        if ratio:
            ymax = max(pm_ind[i], pm_pro[i])
            ax.text(xb[i], ymax * 1.04, f"×{ratio:.2f}", ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in rings_b], fontsize=9)
    ax.set_ylabel("Prix médian du terrain nu (€/m²)")
    ax.set_title("B. Hétérogénéité Sit@del : Promoteurs vs Individuels")
    ax.legend(frameon=False, fontsize=8)

    # Panel C: Urban Teardowns validation vs M3 predicted bare-land price
    ax = axes[2]
    td = stage1["teardown_validation"]
    if "_plot_obs_m2" in td and len(td["_plot_obs_m2"]) > 0:
        obs = td["_plot_obs_m2"]
        prd = td["_plot_pred_m2"]
        is_p = td["_plot_prom"]
        lo, hi = 50.0, 5000.0
        ax.scatter(prd[~is_p], obs[~is_p], s=14, alpha=0.45, color="#1f77b4", label=f"Démolition indiv. (N={int((~is_p).sum())})")
        if is_p.sum() > 0:
            ax.scatter(prd[is_p], obs[is_p], s=22, alpha=0.65, color="#d62728", marker="^", label=f"Démolition promoteur (N={int(is_p.sum())})")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Parité (obs = M3)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        r_all = td.get("all", {})
        ax.text(
            0.05,
            0.88,
            f"Ratio méd. Obs/M3 = {r_all.get('median_ratio_obs_to_m3', 0):.2f}\nr(log) = {r_all.get('corr_log', 0):.3f}",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
        )
        ax.set_xlabel("Prix foncier nu prédit par M3 (€/m²)")
        ax.set_ylabel("Prix observé maison démolie (€/m² sol)")
        ax.set_title("C. Validation directe : Teardowns (Permis de démolir)")
        ax.legend(frameon=False, fontsize=7.8, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Données teardowns insuffisantes", ha="center", va="center")

    fig.suptitle("Phase 5 (Volet 1) — Amélioration physique du foncier nu & Validation Sit@del (IDF)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "01_stage1_cama_sitadel_teardowns.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_land_rent_decomposition(
    decomp: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Flagship Economics Figure: Partial/Bounded & Shapley-Owen Decomposition of Land Rent."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    blocks = ["B1_transit", "B2_plu", "B3_env_noise", "B4_people"]
    short_lbls = ["B1. Transports\n(GTFS)", "B2. PLU &\nConstructibilité", "B3. Env., Bruit\n& Risques", "B4. « Les Gens »\n(IPS + Filosofi)"]

    # Panel A: Partial Identification Bounds [Unique Lower Bound — Shapley — Solo Upper Bound] on Full IDF Field (OLS)
    ax = axes[0]
    d_idf = decomp["full_idf_field_unweighted"]["ols"]
    y_pos = np.arange(len(blocks))
    uni = [100.0 * d_idf["unique_lower_bound"][b] for b in blocks]
    shp = [100.0 * d_idf["shapley"][b] for b in blocks]
    sol = [100.0 * d_idf["solo_upper_bound"][b] for b in blocks]

    for i, b in enumerate(blocks):
        col = BLOCK_COLORS[b]
        ax.plot([uni[i], sol[i]], [i, i], color=col, lw=4.5, alpha=0.35, solid_capstyle="round")
        ax.scatter(uni[i], i, color=col, s=70, marker="|", linewidths=2.5, zorder=4)
        ax.scatter(sol[i], i, color=col, s=55, marker="o", facecolors="white", edgecolors=col, linewidths=1.8, zorder=4)
        ax.scatter(shp[i], i, color=col, s=95, marker="D", zorder=5)
        ax.text(sol[i] + 1.5, i, f"[{uni[i]:.1f}% ; {sol[i]:.1f}%] (Shapley {shp[i]:.1f}%)", va="center", fontsize=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_lbls, fontsize=9)
    ax.set_xlim(-1.0, max(sol) + 42.0)
    ax.set_xlabel("Part de variance de log(p_foncier) expliquée (% de R²)")
    ax.set_title(
        f"A. Bornes partielles — Champ IDF entier (R²={100*d_idf['r2_full']:.1f}%)\n"
        f"Part partagée / tri spatial : {100*d_idf['shared_sorting_variance']:.1f} pts ({d_idf['shared_sorting_pct_of_explained']:.0f}% du R²)"
    )
    # Legend proxy placed cleanly below plot so it never overlaps B1 text
    ax.scatter([], [], color="gray", marker="|", s=70, linewidths=2.5, label="Borne basse (unique ΔR²)")
    ax.scatter([], [], color="gray", marker="D", s=70, label="Shapley-Owen exact")
    ax.scatter([], [], color="gray", marker="o", facecolors="white", edgecolors="gray", s=55, label="Borne haute (seul R²)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    # Panel B: Stacked Shapley-Owen % of Explained Variance Across Rings & Samples (TAB vs Full Field vs Paris/PC/GC)
    ax = axes[1]
    samples_plot = [
        ("pure_tab_all_idf", "TAB purs\nIDF (N=37k)"),
        ("full_idf_field_unweighted", "Champ IDF\n(250 m)"),
        ("full_idf_field_paris", "Dans Paris\n(75)"),
        ("full_idf_field_petite_couronne", "Dans Petite\nCouronne"),
        ("full_idf_field_grande_couronne", "Dans Grande\nCouronne"),
    ]
    samples_avail = [(k, lbl) for k, lbl in samples_plot if k in decomp]
    x2 = np.arange(len(samples_avail))
    bottoms = np.zeros(len(samples_avail))
    for b in blocks:
        vals = [decomp[k]["ols"]["shapley_share_pct"][b] for k, _ in samples_avail]
        ax.bar(x2, vals, 0.58, bottom=bottoms, color=BLOCK_COLORS[b], alpha=0.88, label=short_lbls[blocks.index(b)].replace("\n", " "))
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax.text(x2[i], bottoms[i] + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        bottoms += np.array(vals)

    for i, (k, _) in enumerate(samples_avail):
        r2_v = 100.0 * decomp[k]["ols"]["r2_full"]
        ax.text(x2[i], 102.5, f"R²={r2_v:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in samples_avail], fontsize=8.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Part relative du R² expliqué (Shapley-Owen, %)")
    ax.set_title("B. Poids relatif : Infrastructures vs « Les Gens » par couronne")
    ax.legend(frameon=False, fontsize=7.6, loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2)

    # Panel C: Conditional Semi-Elasticities (Pooled vs Within-Commune FE) on Full IDF Land Field & Pure TAB
    ax = axes[2]
    el_pool = decomp["full_idf_field_elasticities_pooled"]["params"]
    el_fe = decomp["full_idf_field_elasticities_within_commune"]["params"]
    el_tab_fe = decomp["pure_tab_elasticities_within_commune"]["params"]
    vars_show = [
        ("ips_public_per_10pt", "+10 pts IPS collège public"),
        ("transit_best_per_10min", "+10 min transport (GTFS)"),
        ("in_peb_major_airport", "Zone PEB aéroport (Orly/CDG)"),
        ("near_highway_200m", "Autoroute < 200 m"),
        ("near_river_300m", "Seine / Marne < 300 m"),
        ("risque_inondation", "Risque inondation"),
        ("contrainte_abf", "Périmètre patrimoine ABF"),
    ]
    vars_ok = [(k, lbl) for k, lbl in vars_show if k in el_pool and k in el_fe]
    y3 = np.arange(len(vars_ok))
    h = 0.25
    v_pool = [el_pool[k]["pct_effect"] for k, _ in vars_ok]
    v_fe = [el_fe[k]["pct_effect"] for k, _ in vars_ok]
    v_tfe = [el_tab_fe.get(k, {}).get("pct_effect", 0.0) for k, _ in vars_ok]

    ax.barh(y3 + h, v_pool, h, color="#1f77b4", alpha=0.85, label="Champ IDF (global)")
    ax.barh(y3, v_fe, h, color="#d62728", alpha=0.88, label="Champ IDF (intra-commune FE)")
    ax.barh(y3 - h, v_tfe, h, color="#2ca02c", alpha=0.85, label="TAB purs (intra-commune FE)")
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_yticks(y3)
    ax.set_yticklabels([lbl for _, lbl in vars_ok], fontsize=8.3)
    ax.set_xlabel("Effet conditionnel sur le prix du foncier nu (%)")
    ax.set_title("C. Élasticités partielles (toutes choses égales par ailleurs)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    fig.suptitle("Phase 5 (Volet 2) — De quoi la valeur du foncier est-elle faite ? (Décomposition partielle IDF)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "02_land_rent_partial_decomposition.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_ips_vs_transit_maps(
    field_p5: pl.DataFrame,
    out_dir: Path,
) -> Path:
    """Visual spatial anatomy: GTFS Travel Time to CBD vs Public Middle-School IPS vs Bare-Land Price."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    g1 = (
        field_p5.with_columns(
            (pl.col("x_l93") // 1000).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 1000).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            pl.col("x_l93").mean().alias("x"),
            pl.col("y_l93").mean().alias("y"),
            pl.col("transit_best_cbd_min").median().alias("t_cbd"),
            pl.col("ips_college_public_idw3").median().alias("ips"),
            pl.col("p_land_m2_med").median().alias("p_land"),
        )
    )
    xk = g1["x"].to_numpy() / 1000.0
    yk = g1["y"].to_numpy() / 1000.0

    # A: GTFS Transit Time
    sc0 = axes[0].scatter(xk, yk, c=np.clip(g1["t_cbd"].to_numpy(), 5, 95), s=6, cmap="viridis_r", marker="s", linewidths=0)
    plt.colorbar(sc0, ax=axes[0], shrink=0.8, label="Minutes (porte-à-porte pointe)")
    axes[0].set_title("A. Accessibilité réelle IDFM GTFS\n(min vers Châtelet / La Défense)")
    axes[0].set_aspect("equal")

    # B: Public Middle School IPS
    sc1 = axes[1].scatter(xk, yk, c=np.clip(g1["ips"].to_numpy(), 75, 145), s=6, cmap="RdYlBu", marker="s", linewidths=0)
    plt.colorbar(sc1, ax=axes[1], shrink=0.8, label="IPS collèges publics (DEPP)")
    axes[1].set_title("B. Géographie sociale (« Les Gens »)\nIPS des collèges publics (IDW-3)")
    axes[1].set_aspect("equal")

    # C: Residual of log(p_land) after Transit+PLU+Env vs IPS (binned scatter!)
    sub = field_p5.filter(pl.col("couronne") == "petite_couronne")
    ips_pc = sub["ips_college_public_idw3"].to_numpy()
    t_pc = sub["transit_best_cbd_min"].to_numpy()
    y_pc = sub["log_p_land_m2"].to_numpy()
    # Residualize y_pc on transit + FAR + PEB
    X_ctrl = np.column_stack(
        [
            np.ones(len(y_pc)),
            t_pc,
            np.log(np.maximum(t_pc, 2.0)),
            np.log1p(np.maximum(sub["local250_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
            sub["in_peb_major_airport"].fill_null(0.0).to_numpy(),
        ]
    )
    beta, *_ = np.linalg.lstsq(X_ctrl, y_pc, rcond=None)
    resid = y_pc - X_ctrl @ beta
    # Binned scatter in 20 quantiles of IPS
    qs = np.quantile(ips_pc, np.linspace(0.02, 0.98, 20))
    bx, by, bse = [], [], []
    for i in range(len(qs) - 1):
        m = (ips_pc >= qs[i]) & (ips_pc < qs[i + 1])
        if m.sum() >= 10:
            bx.append(float(np.mean(ips_pc[m])))
            by.append(float(np.mean(resid[m])))
            bse.append(float(np.std(resid[m]) / np.sqrt(m.sum())))
    axes[2].errorbar(bx, by, yerr=1.96 * np.array(bse), fmt="o-", color="#d62728", lw=2.0, capsize=3)
    axes[2].axhline(0.0, color="gray", ls="--", lw=0.9)
    axes[2].set_xlabel("IPS collège public (Petite Couronne 92/93/94)")
    axes[2].set_ylabel("Résidu log(p_foncier) à temps GTFS & FAR égaux")
    axes[2].set_title("C. Effet « Les Gens » à accessibilité & PLU constants\n(Petite Couronne — ex. 92 Ouest vs 93 Est)")

    fig.suptitle("Anatomie spatiale IDF : Géographie concentrique (GTFS) vs Géographie Ouest-Est (IPS)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "03_spatial_anatomy_gtfs_vs_ips.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------


def _write_phase5_report(
    out_dir: Path,
    summary: dict[str, Any],
) -> Path:
    s1 = summary["stage1"]
    s2 = summary["stage2_decomposition"]
    cama = s1["cama_ablation"]
    diag = s1["sitadel_tab_diagnostic"]
    td = s1["teardown_validation"]

    d_idf = s2["full_idf_field_unweighted"]["ols"]
    d_idf_w = s2["full_idf_field_dwelling_weighted"]["ols"]
    d_idf_gbdt = s2["full_idf_field_unweighted"].get("gbdt_cv", {})

    el_pool = s2["full_idf_field_elasticities_pooled"]["params"]
    el_fe = s2["full_idf_field_elasticities_within_commune"]["params"]
    el_tfe = s2["pure_tab_elasticities_within_commune"]["params"]

    def _fmt_pct(v: float | None) -> str:
        return f"{v:.1f} %" if v is not None else "—"

    lines = [
        "# Phase 5 — Enrichissement physique pur (GTFS, Sit@del, Bruit) & Décomposition partielle de la rente foncière (« Infrastructures vs Les Gens »)",
        "",
        "Ce volet applique strictement la séparation économétrique entre :",
        "1. **Volet 1 (Estimation du foncier nu — zéro variable sociale)** : tester si de vraies variables physiques, de transport (GTFS temps réel en pointe) et d'environnement/bruit (PEB aéroports DGAC, autoroutes, cours d'eau) + les permis Sit@del2/3 améliorent significativement l'estimation CAMA du foncier nu et permettent une validation directe sur les *teardowns*.",
        "2. **Volet 2 (Contribution économique — décomposition partielle de la rente foncière)** : quantifier de manière honnête et bornée (bornes uniques $\\Delta R^2$, bornes hautes, décomposition exacte de Shapley-Owen et **part partagée de tri spatial**) la contribution de quatre blocs disjoints à $\\log p_L(s)$ : **Transports (GTFS)**, **PLU/Constructibilité**, **Environnement/Bruit** et **« Les Gens » (IPS collèges publics + Filosofi 200 m)**.",
        "",
        "---",
        "",
        "## 1. Nouvelles sources open-data intégrées (100 % sans clé API)",
        "",
        f"- **IDFM GTFS pointe matinale (07h00–09h30)** : **{summary['enrichment_counts']['n_gtfs_stations']:,}** gares/stations ferrées (Métro, RER, Transilien, Tram) avec graphes de temps de trajet réels vers Châtelet–Les Halles et La Défense + fréquence de pointe (trains/h).",
        f"- **Sit@del2/3 officiel SDES (IDF)** : **{summary['enrichment_counts']['n_sitadel_pc_links']:,}** liens parcelle–permis de construire logements et **{summary['enrichment_counts']['n_sitadel_pd_links']:,}** liens parcelle–permis de démolir.",
        f"- **Environnement & Bruit (IGN Géoplateforme WFS)** : **{summary['enrichment_counts']['n_peb_polygons']}** zones réglementaires DGAC PEB (Orly, Roissy-CDG, Le Bourget, Toussus, etc.), réseau autoroutier/voies rapides IGN et réseau hydrographique majeur.",
        f"- **IPS Collèges publics & privés (DEPP + Annuaire Éducation)** : **{summary['enrichment_counts']['n_ips_colleges']:,}** collèges géocodés en IDF (*strictement réservés au Volet 2 explicatif*).",
        "",
        "---",
        "",
        "## 2. Volet 1 — Amélioration physique du modèle foncier nu & Validation Sit@del",
        "",
        "### 2.1 Ablation CAMA sur terrains à bâtir purs (CV 1 km & Hors-temps 2024–2026)",
        "",
        "| Spécification (0 variable sociale) | CV 1 km MdAPE | CV 1 km COD (IDF) | CV 1 km COD (GC) | CV 1 km COD (PC) | Temporel 2024–26 COD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sk, slbl in [
        ("S0_phase3_baseline", "S0 — Baseline Phase 3 (euclidien + PLU + FAR)"),
        ("S1_plus_gtfs_transit", "S1 — + Temps de trajet GTFS pointe & fréquence"),
        ("S2_plus_gtfs_and_env_noise", "S2 — + Bruit PEB, autoroutes, fleuves & risques"),
        ("S3_oracle_plus_sitadel_density", "S3 — Oracle diagnostique (+ densité projet Sit@del)"),
    ]:
        c1 = cama[sk]["cv_1km"]
        ct = cama[sk]["temporal_2024_2026"]
        lines.append(
            f"| {slbl} | {c1['all']['mdape_pct']:.1f} % | **{c1['all']['cod_pct']:.1f} %** | "
            f"{c1['grande_couronne']['cod_pct']:.1f} % | {c1['petite_couronne']['cod_pct']:.1f} % | "
            f"{ct['all']['cod_pct']:.1f} % |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Diagnostic Sit@del : pourquoi le COD reste plus élevé en Petite Couronne",
            "",
            "| Zone | TAB total | Appariés à un PC Sit@del | Part Promoteurs (≥4 log.) parmi PC | Prix méd. TAB Individuel | Prix méd. TAB Promoteur | Ratio Promoteur / Indiv. |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rk, rlbl in [("all_idf", "IDF entier"), ("grande_couronne", "Grande Couronne"), ("petite_couronne", "Petite Couronne")]:
        d = diag[rk]
        pm_i = f"{d['median_pm2_indiv']:,.0f} €/m²" if d["median_pm2_indiv"] else "—"
        pm_p = f"{d['median_pm2_promoter']:,.0f} €/m²" if d["median_pm2_promoter"] else "—"
        rat = f"**×{d['promoter_to_indiv_ratio']:.2f}**" if d["promoter_to_indiv_ratio"] else "—"
        lines.append(
            f"| {rlbl} | {d['n_tab']:,} | {d['n_matched_any_pc']:,} ({d['pct_matched_pc']:.1f} %) | "
            f"{d['n_promoter_tab']:,} ({d['pct_promoter_of_matched']:.1f} %) | {pm_i} | {pm_p} | {rat} |"
        )

    lines.extend(
        [
            "",
            "### 2.3 Validation directe en zone dense : Maisons démolies (*Teardowns* Sit@del)",
            "",
        ]
    )
    if "all" in td:
        td_all = td["all"]
        td_pc = td.get("petite_couronne", {})
        td_gc = td.get("grande_couronne", {})
        td_np = td.get("non_promoter_teardowns", {})
        td_pr = td.get("promoter_teardowns", {})
        lines.extend(
            [
                f"Nous identifions **{td['n_teardowns']:,} ventes de maisons** suivies d'un permis de démolir ou d'une démolition-reconstruction Sit@del sur la même parcelle :",
                f"- **IDF entier** ($N = {td_all['n']:,}$) : prix observé médian = **{td_all['median_obs_m2']:,.0f} €/m² sol** vs prédiction foncier nu `M3` = **{td_all['median_m3_pred_m2']:,.0f} €/m²** → ratio médian **`{td_all['median_ratio_obs_to_m3']:.3f}`**, corrélation log **`r = {td_all['corr_log']:.3f}`**.",
                f"- **Petite Couronne** ($N = {td_pc.get('n', 0):,}$): ratio médian = **`{td_pc.get('median_ratio_obs_to_m3', '—')}`** (`{td_pc.get('median_obs_m2', '—')} €/m²` obs vs `{td_pc.get('median_m3_pred_m2', '—')} €/m²` M3) | **Grande Couronne** ($N = {td_gc.get('n', 0):,}$): ratio = **`{td_gc.get('median_ratio_obs_to_m3', '—')}`**.",
                f"- **Démolition individuelle** ($N = {td_np.get('n', 0):,}$): ratio = **`{td_np.get('median_ratio_obs_to_m3', '—')}`** vs **Démolition promoteur** ($N = {td_pr.get('n', 0):,}$): ratio = **`{td_pr.get('median_ratio_obs_to_m3', '—')}`** (prime de densification réglementaire).",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 3. Volet 2 — Décomposition partielle de la rente foncière : « Infrastructures/PLU/Bruit vs Les Gens »",
            "",
            "### 3.1 Quantification partielle bornée (Unique $\\Delta R^2$ vs Shapley-Owen vs Borne haute & Part partagée)",
            "",
            "Sur le **champ foncier nu complet d'Île-de-France** (maille 250 m, $N = "
            + f"{s2['full_idf_field_unweighted']['n_obs']:,}$ carreaux résidentiels incluant Paris, $R^2_{{\\text{{OLS}}}} = {100*d_idf['r2_full']:.1f}\\%$ ; "
            + f"pondéré logements $R^2 = {100*d_idf_w['r2_full']:.1f}\\%$ ; GBDT hors-échantillon $R^2 = {100*d_idf_gbdt.get('r2_full', 0):.1f}\\%$) :",
            "",
            "| Bloc explicatif | Borne basse (Unique $\\Delta R^2$) | Shapley-Owen exact (pts $R^2$) | Part relative du $R^2$ (Shapley) | Borne haute (Seul $R^2$) | Shapley GBDT (CV) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for b, lbl in [
        ("B1_transit", "B1. Transports & Emplois (GTFS)"),
        ("B2_plu", "B2. Urbanisme, PLU & Constructibilité"),
        ("B3_env_noise", "B3. Environnement, Bruit & Risques"),
        ("B4_people", "B4. « Les Gens » (IPS + Filosofi)"),
    ]:
        gb_sh = d_idf_gbdt.get("shapley_share_pct", {}).get(b)
        lines.append(
            f"| **{lbl}** | {100*d_idf['unique_lower_bound'][b]:.1f} % | "
            f"**{100*d_idf['shapley'][b]:.1f} %** | **{d_idf['shapley_share_pct'][b]:.1f} %** | "
            f"{100*d_idf['solo_upper_bound'][b]:.1f} % | {_fmt_pct(gb_sh)} |"
        )
    lines.extend(
        [
            f"| **Variance partagée / tri spatial inséparable** | — | **{100*d_idf['shared_sorting_variance']:.1f} pts** | **{d_idf['shared_sorting_pct_of_explained']:.1f} % du $R^2$** | — | — |",
            "",
            (
                f"> **Constat d'identification honnête** : la somme des contributions *strictement uniques* vaut seulement **{100*d_idf['sum_unique']:.1f} %** sur **{100*d_idf['r2_full']:.1f} %** expliqués ; "
                f"**{100*d_idf['shared_sorting_variance']:.1f} points de $R^2$ ({d_idf['shared_sorting_pct_of_explained']:.0f} % de la variance expliquée)** proviennent du **tri spatial partagé** entre accessibilité, densité PLU et composition sociale "
                f"(recouvrement 2-à-2 Transports $\\cap$ « Les Gens » = **{100*d_idf['pairwise_overlap']['B1_transit_x_B4_people']:.1f} pts**, PLU $\\cap$ « Les Gens » = **{100*d_idf['pairwise_overlap']['B2_plu_x_B4_people']:.1f} pts**)."
            ),
            "",
            "### 3.2 Renversement spectaculaire selon l'échelle géographique (Région entière vs Intra-couronne)",
            "",
            "| Échantillon / Couronne | $N$ | $R^2$ total | B1. Transports (Shapley %) | B2. PLU (Shapley %) | B3. Env/Bruit (Shapley %) | **B4. « Les Gens » (Shapley %)** | Borne unique B4 ($\\Delta R^2$) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, lbl in [
        ("pure_tab_all_idf", "TAB purs — IDF entier (0 modèle bâti)"),
        ("full_idf_field_unweighted", "Champ foncier 250 m — IDF entier"),
        ("full_idf_field_dwelling_weighted", "Champ foncier 250 m — IDF (pondéré log.)"),
        ("full_idf_field_paris", "**Intra-Paris (75)**"),
        ("full_idf_field_petite_couronne", "**Intra-Petite Couronne (92/93/94)**"),
        ("full_idf_field_grande_couronne", "**Intra-Grande Couronne (77/78/91/95)**"),
    ]:
        if k not in s2:
            continue
        o = s2[k]["ols"]
        sh = o["shapley_share_pct"]
        lines.append(
            f"| {lbl} | {s2[k]['n_obs']:,} | {100*o['r2_full']:.1f} % | "
            f"{sh['B1_transit']:.1f} % | {sh['B2_plu']:.1f} % | {sh['B3_env_noise']:.1f} % | "
            f"**{sh['B4_people']:.1f} %** | {100*o['unique_lower_bound']['B4_people']:.1f} pts |"
        )

    lines.extend(
        [
            "",
            "### 3.3 Élasticités conditionnelles (globales & intra-commune, erreurs-types clusterisées par commune)",
            "",
            "| Variable | Champ IDF (global) | Champ IDF (**intra-commune FE**) | TAB purs (**intra-commune FE**) |",
            "|---|---:|---:|---:|",
        ]
    )
    for vkey, vlbl in [
        ("ips_public_per_10pt", "**+10 pts d'IPS collège public (IDW-3)**"),
        ("log_filo_income", "+10 % revenu médian Filosofi (approx. 0.1×coef)"),
        ("transit_best_per_10min", "+10 min temps de trajet GTFS vers CBD"),
        ("log_local250_far_p90", "Constructibilité locale (log(1 + FAR p90))"),
        ("in_peb_major_airport", "Zone bruit aéroport PEB (Orly/CDG/Le Bourget)"),
        ("near_highway_200m", "Proximité autoroute / voie rapide (< 200 m)"),
        ("near_river_300m", "Proximité fleuve / canal (< 300 m)"),
        ("risque_inondation", "Zone à risque inondation"),
        ("contrainte_abf", "Périmètre patrimoine ABF"),
    ]:
        def _cell(dct: dict[str, Any], key: str) -> str:
            if key not in dct:
                return "—"
            p = dct[key]
            if key == "log_filo_income":
                val = 10.0 * p["coef"]
                return f"{val:+.2f} % (t={p['t']:.1f})"
            return f"{p['pct_effect']:+.2f} % (t={p['t']:.1f})"

        lines.append(f"| {vlbl} | {_cell(el_pool, vkey)} | **{_cell(el_fe, vkey)}** | {_cell(el_tfe, vkey)} |")

    lines.extend(
        [
            "",
            "### 3.4 Implication directe pour la faisabilité et la théorie économique de la LVT",
            "",
            "- À l'échelle **métropolitaine** (gradient centre–périphérie), la rente foncière est dominée par la conjonction indissociable entre **accessibilité aux emplois/transports (GTFS)**, **droits à bâtir (PLU/FAR)** et **tri spatial**.",
            "- Mais dès que l'on raisonne **à distance / couronne donnée** (notamment en **Petite Couronne**, où le contraste Ouest 92 vs Nord-Est 93 est massif à temps de transport GTFS égal, et **à l'intérieur même de Paris**), le bloc **« Les Gens » (IPS scolaire + composition socio-économique)** devient le **premier déterminant explicatif** de la rente foncière — y compris **à l'intérieur d'une même commune** (FE commune).",
            "- Cela confirme l'intuition économique profonde : la LVT ne taxe pas une « terre magique » purement ricardienne, mais une **rente collective d'agglomération et de tri social (effets de pairs / carte scolaire / aménités publiques)**. Par conséquent, si la LVT reste fiscalement neutre sur l'offre de logements (inélasticité du sol) et redistributive, sa base fiscale est en partie endogène aux politiques publiques d'éducation, de mixité sociale et de transport.",
            "",
            "## Figures",
            "- [01_stage1_cama_sitadel_teardowns.png](01_stage1_cama_sitadel_teardowns.png)",
            "- [02_land_rent_partial_decomposition.png](02_land_rent_partial_decomposition.png)",
            "- [03_spatial_anatomy_gtfs_vs_ips.png](03_spatial_anatomy_gtfs_vs_ips.png)",
        ]
    )

    out_path = out_dir / "phase5_land_rent_decomposition_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Phase 5 report written: %s", out_path)
    return out_path


def run_phase5(cfg: ProjectConfig, force_download: bool = False) -> dict[str, Any]:
    """Run complete Phase 5 pipeline."""
    root = cfg.root_dir
    raw_cfg = cfg.raw

    out_dir = cfg.path("reports_phase5")

    # 1. Build/load Phase 5 open-data datasets
    stations_df = build_idfm_transit_times(raw_cfg, root, force=force_download)
    pc_df, pd_df = build_sitadel_idf(raw_cfg, root, force=force_download)
    peb_gdf, hw_pts, riv_pts = build_env_noise_idf(raw_cfg, root, force=force_download)
    ips_df = build_ips_colleges_idf(raw_cfg, root, force=force_download)

    # 2. Load enriched analytical panel & deployed Stage-1 models
    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    houses, tabs = _prepare_samples(panel)
    deployed = joblib.load(cfg.path("processed") / "idf_land_models.joblib")
    m3_houses = deployed["m3_houses"]
    m_appts = deployed["m_appts"]
    alpha_hab_by_ring = deployed["alpha_hab_by_ring"]

    # 3. Enrich TAB & Houses with GTFS, Env/Noise, IPS (Stage-2 only), and Sit@del permits
    logger.info("Attaching Phase 5 features to TAB (%d) and Houses (%d)...", tabs.height, houses.height)
    tabs_p5 = _attach_spatial_p5_features(tabs, stations_df, peb_gdf, hw_pts, riv_pts, ips_df)
    tabs_p5 = attach_sitadel_flags_to_dvf(tabs_p5, pc_df, pd_df)

    houses_p5 = _attach_spatial_p5_features(houses, stations_df, peb_gdf, hw_pts, riv_pts, ips_df)
    houses_p5 = attach_sitadel_flags_to_dvf(houses_p5, pc_df, pd_df)

    # 4. Stage 1: Pure physical/regulatory/transit CAMA evaluation + Teardowns
    stage1 = evaluate_stage1_improvements(tabs_p5, houses_p5, m3_houses)

    # 5. Build 250 m full IDF residential bare-land field (reusing calibrated Phase 3-4 valuation stock)
    val_stock, _ = run_idf_lvt_simulation(
        cfg,
        m3_houses=m3_houses,
        m_appts=m_appts,
        alpha_hab_by_ring=alpha_hab_by_ring,
    )
    field_250_p5 = _build_250m_idf_land_field(val_stock, panel, stations_df, peb_gdf, hw_pts, riv_pts, ips_df)

    # 6. Stage 2: Honest Partial Land-Rent Decomposition
    stage2 = run_land_rent_decomposition(tabs_p5, field_250_p5)

    # 7. Figures
    _plot_stage1_cama_and_teardowns(stage1, out_dir)
    _plot_land_rent_decomposition(stage2, out_dir)
    _plot_ips_vs_transit_maps(field_250_p5, out_dir)

    # Clean numpy arrays out before JSON serialization
    td_clean = {k: v for k, v in stage1["teardown_validation"].items() if not k.startswith("_plot_")}
    stage1_json = {**stage1, "teardown_validation": td_clean}

    summary = {
        "enrichment_counts": {
            "n_gtfs_stations": stations_df.height,
            "n_sitadel_pc_links": pc_df.height,
            "n_sitadel_pd_links": pd_df.height,
            "n_peb_polygons": len(peb_gdf),
            "n_highway_vertices": len(hw_pts),
            "n_river_vertices": len(riv_pts),
            "n_ips_colleges": ips_df.height,
        },
        "stage1": stage1_json,
        "stage2_decomposition": stage2,
    }

    with open(out_dir / "phase5_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _write_phase5_report(out_dir, summary)
    return summary
