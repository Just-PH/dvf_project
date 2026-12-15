"""Phase 3 orchestrator: Buildability proxies, Realistic CAMA CV, Apartments/Paris, Continuity Test, and LVT Simulation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from lvt_idf.analysis.phase1_experiments import _prepare_samples
from lvt_idf.analysis.phase3_lvt_simulation import run_idf_lvt_simulation
from lvt_idf.config import ProjectConfig
from lvt_idf.models.phase1_baselines import CONSTRUCTION_PERIODS
from lvt_idf.models.phase2_joint import M3JointLandModel
from lvt_idf.models.phase3_apartments import (
    ApartmentBuilderModel,
    calibrate_apartment_far,
    run_maison_appart_continuity_test,
)
from lvt_idf.models.phase3_cama_eval import (
    build_buildability_proxies,
    run_realistic_cama_evaluation,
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


def _plot_realistic_cama(cama_res: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    labels = [
        "5 km CV\n(base)",
        "5 km CV\n(+droits bâtir)",
        "1 km CV\n(+droits bâtir)",
        "Temporel\n24–26 (GBDT)",
        "Temporel\n24–26 (M3)",
        "Temporel\nTAB pavil.",
    ]
    all_cod = [
        cama_res["cv_5km_base"]["all"]["cod_pct"],
        cama_res["cv_5km_buildability"]["all"]["cod_pct"],
        cama_res["cv_1km_buildability"]["all"]["cod_pct"],
        cama_res["temporal_2024_2026_gbdt"]["all"]["cod_pct"],
        cama_res["temporal_2024_2026_m3_joint"]["all"]["cod_pct"],
        cama_res["temporal_2024_2026_gbdt"]["clean_residential_tab"]["cod_pct"],
    ]
    all_mdape = [
        cama_res["cv_5km_base"]["all"]["mdape_pct"],
        cama_res["cv_5km_buildability"]["all"]["mdape_pct"],
        cama_res["cv_1km_buildability"]["all"]["mdape_pct"],
        cama_res["temporal_2024_2026_gbdt"]["all"]["mdape_pct"],
        cama_res["temporal_2024_2026_m3_joint"]["all"]["mdape_pct"],
        cama_res["temporal_2024_2026_gbdt"]["clean_residential_tab"]["mdape_pct"],
    ]

    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, all_mdape, w, color="#1f77b4", alpha=0.88, label="MdAPE (%)")
    ax.bar(x + w / 2, all_cod, w, color="#d62728", alpha=0.82, label="IAAO COD (%)")
    ax.axhline(20.0, color="green", ls="--", lw=1.2, label="Seuil IAAO COD (20 %)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_title("A. Précision CAMA : CV 5 km vs 1 km vs Temporelle 2024–2026")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8.2)

    # Panel B: Petite Couronne vs Grande Couronne COD drop
    ax = axes[1]
    reg_keys = ["cv_5km_base", "cv_5km_buildability", "cv_1km_buildability", "temporal_2024_2026_gbdt"]
    reg_lab = ["5 km\n(base)", "5 km\n(+bâtir)", "1 km\n(+bâtir)", "Temporel\n24–26"]
    pc_cod = [cama_res[k]["petite_couronne"]["cod_pct"] for k in reg_keys]
    gc_cod = [cama_res[k]["grande_couronne"]["cod_pct"] for k in reg_keys]
    x2 = np.arange(len(reg_keys))
    ax.plot(x2, pc_cod, marker="o", lw=2.3, color="#d62728", label="Petite Couronne (COD %)")
    ax.plot(x2, gc_cod, marker="s", lw=2.3, color="#1f77b4", label="Grande Couronne (COD %)")
    ax.axhline(20.0, color="green", ls="--", lw=1.1, label="Seuil IAAO (20 %)")
    ax.set_xticks(x2)
    ax.set_xticklabels(reg_lab, fontsize=9)
    ax.set_title("B. Réduction du COD par proxy droits à bâtir & validation réaliste")
    ax.set_ylabel("IAAO COD (%)")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "01_cama_validation_realiste_et_droits_batir.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_apartments_and_continuity(
    m_appts: ApartmentBuilderModel,
    mixed: pl.DataFrame,
    cont_sum: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Apartment building vintage & Haussmannian premium + DPE
    ax = axes[0]
    betas = m_appts.building_coefficients()
    p_names = [nm for nm, _, _ in CONSTRUCTION_PERIODS]
    p_labels = ["<1914", "1914–44", "1945–60", "1961–74", "1975–89", "1990–04", "2005–14", "≥2015"]
    vals = [0.0 if nm == "1990_2004" else 100.0 * (np.exp(betas.get(f"period_{nm}", 0.0)) - 1.0) for nm in p_names]
    ax.plot(np.arange(len(p_names)), vals, marker="o", lw=2.2, color="#1f77b4")
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(np.arange(len(p_names)))
    ax.set_xticklabels(p_labels, fontsize=8, rotation=20)
    ax.set_title("A. Courbe d'âge / effet Haussmann sur le bâti collectif")
    ax.set_ylabel("Écart valeur bâti vs 1990–2004 (%)")

    # Panel B: Over-identification scatter (Raw p_sol_appart vs p_sol_maison in mixed 1km cells)
    ax = axes[1]
    colors = {"paris": "#d62728", "petite_couronne": "#1f77b4", "grande_couronne": "#2ca02c"}
    for ring, lab in [("grande_couronne", "Grande Couronne"), ("petite_couronne", "Petite Couronne"), ("paris", "Paris")]:
        s = mixed.filter(pl.col("couronne") == ring)
        if s.is_empty():
            continue
        ax.scatter(s["p_sol_maison"], s["p_sol_appart"], s=14, alpha=0.55, color=colors[ring], label=lab)
    lims = [100, 30000]
    ax.plot(lims, lims, "k--", lw=1.0, label="y = x (même densité)")
    ax.plot(lims, [3 * v for v in lims], "k:", lw=1.0, label="y = 3x (prime densité)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100, 15000)
    ax.set_ylim(100, 60000)
    ax.set_title(f"B. Sur-identification brute ({mixed.height:,} km² mixtes, r={cont_sum['log_corr_raw']:.2f})")
    ax.set_xlabel("Foncier nu Maisons p_L_sol (€/m² sol, log)")
    ax.set_ylabel("Foncier nu Appartements p_L_sol (€/m² sol, log)")
    ax.legend(frameon=False, fontsize=7.8)

    # Panel C: After normalizing by zoning FAR ratio (p_sol_appart / (FAR_a/FAR_m)^eta vs p_sol_maison)
    ax = axes[2]
    for ring, lab in [("grande_couronne", "Grande Couronne"), ("petite_couronne", "Petite Couronne"), ("paris", "Paris")]:
        s = mixed.filter(pl.col("couronne") == ring)
        if s.is_empty():
            continue
        ax.scatter(s["p_sol_maison"], s["p_sol_appart_far_adj"], s=14, alpha=0.55, color=colors[ring], label=lab)
    ax.plot([100, 15000], [100, 15000], "k--", lw=1.2, label="Convergence parfaite (y = x)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100, 15000)
    ax.set_ylim(100, 15000)
    ax.set_title(f"C. Continuité après normalisation densité FAR (η={cont_sum['zoning_density_elasticity_eta']:.2f}, r={cont_sum['log_corr_far_adj']:.2f})")
    ax.set_xlabel("Foncier nu Maisons (€/m² sol, log)")
    ax.set_ylabel("Foncier Appartements normalisé à densité Maison (€/m²)")
    ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    out = out_dir / "02_appartements_paris_et_continuite_maisons.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_paris_and_idf_land_map(val_stock: pl.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

    # Panel A: Full IDF 1km bare land price map (including Paris & collective buildings!)
    g_idf = (
        val_stock.with_columns(
            (pl.col("x_l93") // 1000).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 1000).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            pl.col("p_sol_eur_m2").median().alias("med_psol"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 5)
    )
    ax = axes[0]
    sc1 = ax.scatter(
        g_idf["x_km"],
        g_idf["y_km"],
        c=np.log10(np.clip(g_idf["med_psol"].to_numpy(), 50.0, 50000.0)),
        cmap="inferno",
        s=9,
        alpha=0.92,
    )
    cb1 = plt.colorbar(sc1, ax=ax)
    t1 = [100, 300, 1000, 3000, 10000, 30000]
    cb1.set_ticks([np.log10(v) for v in t1])
    cb1.set_ticklabels([f"{v:,} €".replace(",", " ") for v in t1])
    cb1.set_label("Foncier nu résidentiel (€/m² de sol)")
    ax.set_title("A. Champ foncier nu complet IDF (Maisons + Collectif, Paris inclus)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    # Panel B: Zoom on Paris + Petite Couronne (250 m resolution!)
    g_pc = (
        val_stock.filter(pl.col("couronne").is_in(["paris", "petite_couronne"]))
        .with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            pl.col("p_sol_eur_m2").median().alias("med_psol"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 3)
    )
    ax = axes[1]
    sc2 = ax.scatter(
        g_pc["x_km"],
        g_pc["y_km"],
        c=np.log10(np.clip(g_pc["med_psol"].to_numpy(), 300.0, 60000.0)),
        cmap="inferno",
        s=7,
        alpha=0.92,
    )
    cb2 = plt.colorbar(sc2, ax=ax)
    t2 = [500, 1500, 5000, 15000, 45000]
    cb2.set_ticks([np.log10(v) for v in t2])
    cb2.set_ticklabels([f"{v:,} €".replace(",", " ") for v in t2])
    cb2.set_label("Foncier nu résidentiel (€/m² de sol)")
    ax.set_title("B. Zoom Paris & Petite Couronne (résolution 250 m)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    plt.tight_layout()
    out = out_dir / "03_carte_foncier_nu_idf_et_paris.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_lvt_redistribution(lvt_summary: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Bare land stock & Land Share by department
    deps = [r["dep"] for r in lvt_summary["by_dep"]]
    vl_md = [r["val_foncier_md_eur"] for r in lvt_summary["by_dep"]]
    ls_pct = [r["land_share_pct"] for r in lvt_summary["by_dep"]]
    ax = axes[0]
    x = np.arange(len(deps))
    ax.bar(x, vl_md, color="#1f77b4", alpha=0.85, label="Masse foncière nue (Md€)")
    ax.set_xticks(x)
    ax.set_xticklabels(deps)
    ax.set_ylabel("Valeur du foncier nu (Md€)")
    ax.set_title("A. Masse foncière résidentielle & Land Share par dép.")
    ax2 = ax.twinx()
    ax2.plot(x, ls_pct, marker="o", lw=2.2, color="#d62728", label="Land Share (%)")
    ax2.set_ylabel("Land Share (%)", color="#d62728")
    ax2.set_ylim(20, 95)
    ax2.spines["top"].set_visible(False)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8, loc="upper right")

    # Panel B: Revenue-neutral LVT tax shift by Territory × Typology
    ax = axes[1]
    rt = lvt_summary["by_ring_type"]
    rt_labels = [
        r["group"]
        .replace("paris_", "Paris\n")
        .replace("petite_couronne_", "Petite C.\n")
        .replace("grande_couronne_", "Grande C.\n")
        for r in rt
    ]
    shifts = [r["lvt_vs_prop_shift_pct"] for r in rt]
    bar_cols = ["#d62728" if v > 0 else "#2ca02c" for v in shifts]
    x_rt = np.arange(len(rt))
    ax.bar(x_rt, shifts, color=bar_cols, edgecolor="black", alpha=0.85)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x_rt)
    ax.set_xticklabels(rt_labels, fontsize=8.3)
    ax.set_title("B. Gagnants / Perdants LVT vs Taxe Foncière uniforme (%)")
    ax.set_ylabel("Variation de charge fiscale à recettes constantes (%)")

    # Panel C: Distributional progressivity by Filosofi 200m income decile (D1 -> D10)
    ax = axes[2]
    dec = lvt_summary["by_income_decile"]
    d_nums = [r["decile"] for r in dec]
    d_shifts = [r["lvt_vs_prop_shift_pct"] for r in dec]
    d_cols = ["#d62728" if v > 0 else "#2ca02c" for v in d_shifts]
    ax.bar(d_nums, d_shifts, color=d_cols, edgecolor="black", alpha=0.85)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(d_nums)
    ax.set_xticklabels([f"D{d}" for d in d_nums], fontsize=8.5)
    ax.set_title("C. Incidence redistributive par décile de revenu Filosofi")
    ax.set_xlabel("Décile de revenu médian du carreau 200 m (D1 = plus modeste)")
    ax.set_ylabel("Variation de charge fiscale LVT vs TF uniforme (%)")

    plt.tight_layout()
    out = out_dir / "04_simulation_lvt_et_redistribution.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def run_phase3_experiments(cfg: ProjectConfig) -> Path:
    """Execute complete Phase 3 pipeline: buildability proxies, CAMA CV, Apartments/Paris, Continuity, LVT."""
    interim = cfg.path("interim")
    processed = cfg.path("processed")
    report_dir = cfg.path("reports_phase3")

    panel = pl.read_parquet(processed / "panel_idf_enriched.parquet")

    # 1. Compute open-data buildability proxies & attach to panel
    panel, _ = build_buildability_proxies(
        panel,
        bdnb_path=interim / "bdnb_idf_parcelles.parquet",
        cadastre_path=interim / "cadastre_idf_parcelles.parquet",
    )
    panel.write_parquet(processed / "panel_idf_enriched.parquet", compression="zstd")

    houses, tabs = _prepare_samples(panel)

    # 2. Pillar 1: Realistic CAMA Evaluation (5 km vs 1 km vs Temporal 2024-2026 + buildability proxies)
    cama_res = run_realistic_cama_evaluation(houses, tabs)

    # 3. Pillar 2: Apartments / Paris Model + Maison <-> Appartement Over-Identification Continuity Test
    appts_raw = panel.filter(
        (pl.col("segment") == "appartement_simple")
        & pl.col("x_l93").is_not_null()
        & pl.col("y_l93").is_not_null()
        & (pl.col("surface_bati_appartement") >= 12.0)
        & (pl.col("surface_bati_appartement") <= 400.0)
        & (pl.col("prix_m2_bati") >= 800.0)
        & (pl.col("prix_m2_bati") <= 35000.0)
    )
    appts, alpha_hab_by_ring = calibrate_apartment_far(appts_raw)
    logger.info("Fitting ApartmentBuilderModel on %s IDF apartments (Paris + PC + GC)...", f"{appts.height:,}")
    m_appts = ApartmentBuilderModel(anchor_c_coll_2020=2400.0).fit(appts)

    # Also fit free-cost apartment model on a subsample to test market-implied collective construction cost
    m_appts_free = ApartmentBuilderModel(anchor_c_coll_2020=None, maxiter=160).fit(appts, max_train_rows=180_000)
    logger.info("Apartment market-implied collective cost (free): c_coll_2020 = %.0f €/m²", m_appts_free.c_coll_2020_est_)

    # Full-sample M3 Joint model on houses + TAB
    m3_houses = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, allow_tab_shift=False).fit(houses, tabs)

    mixed_cells, cont_summary = run_maison_appart_continuity_test(houses, appts, m3_houses, m_appts)

    # Compute Paris apartment Land Share & implied ground value headline metrics
    paris_app = appts.filter((pl.col("couronne") == "paris") & pl.col("far_eff").is_not_null())
    cf_paris = m_appts.predict_charge_fonciere_m2(paris_app)
    st_paris = m_appts.predict_structure_m2(paris_app)
    ls_paris_med = 100.0 * float(np.median(cf_paris / (cf_paris + st_paris)))
    psol_paris_med = float(np.median(cf_paris * paris_app["far_eff"].to_numpy()))

    # 4. Pillar 3: Full IDF Residential Stock LVT Simulation (load Phase 2 eta_mir if available)
    eta_mir = -0.0515
    p2_sum_path = cfg.path("reports_phase2") / "phase2_summary.json"
    if p2_sum_path.exists():
        with p2_sum_path.open("r", encoding="utf-8") as f:
            eta_mir = float(json.load(f)["ecb_transmission"]["yoy_land_on_mortgage_lag4m"]["semi_elasticity_per_1pp"])

    val_stock, lvt_summary = run_idf_lvt_simulation(
        cfg, m3_houses, m_appts, alpha_hab_by_ring=alpha_hab_by_ring, eta_mir=eta_mir
    )

    # 5. Figures
    _plot_realistic_cama(cama_res, report_dir)
    _plot_apartments_and_continuity(m_appts, mixed_cells, cont_summary, report_dir)
    _plot_paris_and_idf_land_map(val_stock, report_dir)
    _plot_lvt_redistribution(lvt_summary, report_dir)

    # 6. Markdown Report
    def _tbl(headers: list[str], rows: list[list[str]]) -> str:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        lines.extend("| " + " | ".join(r) + " |" for r in rows)
        return "\n".join(lines)

    cama_rows = []
    for k, label in [
        ("cv_5km_base", "5 km CV (base, sans droits à bâtir)"),
        ("cv_5km_buildability", "5 km CV (+ droits à bâtir BDNB/PLU)"),
        ("cv_1km_buildability", "1 km CV (+ droits à bâtir BDNB/PLU)"),
        ("temporal_2024_2026_gbdt", "Temporelle 2014–23 → 2024–26 (GBDT)"),
        ("temporal_2024_2026_m3_joint", "Temporelle 2014–23 → 2024–26 (M3 Joint)"),
    ]:
        r = cama_res[k]
        a, pc, gc = r["all"], r["petite_couronne"], r["grande_couronne"]
        cama_rows.append(
            [
                label,
                f"{a['median_ratio']:.3f}",
                f"{a['mdape_pct']:.1f} %",
                f"{a['cod_pct']:.1f} %",
                f"{a['prd']:.3f}",
                f"{pc['mdape_pct']:.1f}% / {pc['cod_pct']:.1f}%",
                f"{gc['mdape_pct']:.1f}% / {gc['cod_pct']:.1f}%",
            ]
        )
    cl_tab = cama_res["temporal_2024_2026_gbdt"]["clean_residential_tab"]
    cama_rows.append(
        [
            "Temporelle 24–26 — TAB pavillonnaires (200–2000 m²)",
            f"{cl_tab['median_ratio']:.3f}",
            f"{cl_tab['mdape_pct']:.1f} %",
            f"{cl_tab['cod_pct']:.1f} %",
            f"{cl_tab['prd']:.3f}",
            "—",
            "—",
        ]
    )

    cont_rows = []
    for ring, v in cont_summary["by_ring"].items():
        cont_rows.append(
            [
                ring,
                str(v["n_cells"]),
                f"{v['med_p_sol_maison']:,.0f} €".replace(",", " "),
                f"{v['med_p_sol_appart']:,.0f} €".replace(",", " "),
                f"{v['med_far_maison']:.2f} → {v['med_far_appart']:.2f}",
                f"×{v['med_ratio_p_sol']:.2f}",
                f"{v['med_ratio_after_far_adj']:.2f}",
            ]
        )

    dep_rows = [
        [
            r["dep"],
            f"{r['n_logements']:,}".replace(",", " "),
            f"{r['val_totale_md_eur']:.0f} Md€",
            f"{r['val_foncier_md_eur']:.0f} Md€",
            f"{r['land_share_pct']:.1f} %",
            f"{r['p_sol_med_eur_m2']:,.0f} €".replace(",", " "),
            f"{r['lvt_vs_prop_shift_pct']:+.1f} %",
        ]
        for r in lvt_summary["by_dep"]
    ]

    rt_rows = [
        [
            r["group"],
            f"{r['n_logements']:,}".replace(",", " "),
            f"{r['val_foncier_md_eur']:.0f} Md€",
            f"{r['land_share_pct']:.1f} %",
            f"{r['tax_prop_par_log_eur']:,.0f} €".replace(",", " "),
            f"{r['tax_lvt_par_log_eur']:,.0f} €".replace(",", " "),
            f"{r['lvt_vs_prop_shift_pct']:+.1f} %",
        ]
        for r in lvt_summary["by_ring_type"]
    ]

    dec_rows = [
        [
            f"D{r['decile']}",
            f"{r['rev_med_eur']:,.0f} €".replace(",", " "),
            f"{r['share_maisons_pct']:.1f} %",
            f"{r['land_share_pct']:.1f} %",
            f"{r['tax_prop_par_log_eur']:,.0f} €".replace(",", " "),
            f"{r['tax_lvt_par_log_eur']:,.0f} €".replace(",", " "),
            f"{r['lvt_vs_prop_shift_pct']:+.1f} %",
        ]
        for r in lvt_summary["by_income_decile"]
    ]

    app_b = m_appts.building_coefficients()
    tot = lvt_summary["idf_totals"]

    md = [
        "# Phase 3 — Droits à bâtir, Validation CAMA réaliste, Appartements/Paris & Simulation LVT IDF",
        "",
        "## 1. Validation CAMA réaliste & apport des proxies de droits à bâtir (BDNB + PLU)",
        _tbl(
            ["Protocole de validation", "Med. Ratio", "MdAPE", "IAAO COD", "IAAO PRD", "Petite C. (MdAPE/COD)", "Grande C. (MdAPE/COD)"],
            cama_rows,
        ),
        "",
        "## 2. Extension aux 1,18 M d'appartements (Paris inclus) & test de sur-identification",
        f"- **Appartements analysés** : **{appts.height:,}** (dont **{paris_app.height:,}** à Paris intra-muros)".replace(",", " "),
        f"- **Coût collectif implicite estimé librement (`M_appts_free`)** : **$c_{{\\text{{coll}},2020}} = {m_appts_free.c_coll_2020_est_:.0f}$ €/m²** (ancrage retenu : `2 400 €/m²`)",
        f"- **Paris intra-muros** : **Land Share médian = {ls_paris_med:.1f} %** | **Prix du sol nu médian = {psol_paris_med:,.0f} €/m² de terrain**".replace(",", " "),
        f"- **Effets bâtis collectifs (réf. 1990–2004, DPE D)** : `<1914` (Haussmann/ancien) = **{100*(np.exp(app_b.get('period_pre_1914',0))-1):+.1f} %**, `DPE F` = **{100*(np.exp(app_b.get('dpe_F',0))-1):+.1f} %**, `DPE G` = **{100*(np.exp(app_b.get('dpe_G',0))-1):+.1f} %**, `bâti patrimonial` = **{100*(np.exp(app_b.get('bati_patrimonial',0))-1):+.1f} %**.",
        "",
        f"### Test de continuité Maisons ↔ Appartements ({cont_summary['n_mixed_cells_1km']:,} mailles mixtes 1×1 km)".replace(",", " "),
        f"- **Corrélation spatiale brute** $\\text{{corr}}(\\log p_{{\\text{{sol,appart}}}}, \\log p_{{\\text{{sol,maison}}}})$ = **{cont_summary['log_corr_raw']:.3f}** | **Après normalisation densité FAR** = **{cont_summary['log_corr_far_adj']:.3f}**",
        f"- **Élasticité de densité réglementaire** $\\hat{{\\eta}}_{{\\text{{FAR}}}}$ = **{cont_summary['zoning_density_elasticity_eta']:.2f}** (un doublement du COS/FAR multiplie le prix du m² de sol par **×{2**cont_summary['zoning_density_elasticity_eta']:.2f}**)",
        _tbl(
            ["Couronne", "Mailles 1 km", "Sol Maisons (€/m²)", "Sol Apparts (€/m²)", "FAR (Mais. → App.)", "Ratio brut A/M", "Ratio normalisé FAR"],
            cont_rows,
        ),
        "",
        "## 3. Simulation fiscale LVT sur l'ensemble du parc résidentiel d'Île-de-France",
        f"- **Parc résidentiel évalué (BDNB + Cadastre)** : **{tot['n_parcelles']:,} parcelles** (**{tot['n_logements']:,} logements**)".replace(",", " "),
        f"- **Patrimoine résidentiel total IDF (2025, taux neutralisés)** : **{tot['val_totale_md_eur']:,.0f} Md€**".replace(",", " "),
        f"- **Dont valeur du foncier nu** : **{tot['val_foncier_md_eur']:,.0f} Md€** (**Land Share agrégé = {tot['aggregate_land_share_pct']:.1f} %**)".replace(",", " "),
        f"- **Dont valeur du bâti** : **{tot['val_bati_md_eur']:,.0f} Md€**".replace(",", " "),
        f"- **Pour lever {tot['target_revenue_md_eur']:.0f} Md€/an à recettes constantes** : taxe foncière uniforme sur valeur totale = **{tot['tau_uniform_prop_pct']:.2f} %** vs **LVT pure = {tot['tau_static_pct']:.2f} %** (statique) / **{tot['tau_post_cap_empirical_pct']:.2f} %** (post-capitalisation BCE) / **{tot['tau_post_cap_perpetuity_pct']:.2f} %** (perpétuité long terme r=3,5%).",
        "",
        "### A. Masse foncière & transfert fiscal par département",
        _tbl(
            ["Dép.", "Logements", "Valeur totale", "Foncier nu", "Land Share", "Sol médian (€/m²)", "Transfert LVT vs TF unif."],
            dep_rows,
        ),
        "",
        "### B. Gagnants / Perdants par couronne & typologie (par logement, pour 10 Md€/an)",
        _tbl(
            ["Segment", "Logements", "Foncier nu", "Land Share", "TF uniforme / log", "LVT pure / log", "Variation (%)"],
            rt_rows,
        ),
        "",
        "### C. Progressivité redistributive par décile de revenu Filosofi 200 m",
        _tbl(
            ["Décile", "Revenu méd.", "Part maisons", "Land Share", "TF uniforme / log", "LVT pure / log", "Variation (%)"],
            dec_rows,
        ),
        "",
        "## 4. Figures générées (`reports/phase3/`)",
        "- `01_cama_validation_realiste_et_droits_batir.png` : Gain des droits à bâtir et validation CAMA (5 km vs 1 km vs temporelle).",
        "- `02_appartements_paris_et_continuite_maisons.png` : Courbe d'âge collective & test de continuité sur-identifié Maisons ↔ Appartements.",
        "- `03_carte_foncier_nu_idf_et_paris.png` : Carte du foncier nu sur toute l'IDF + zoom 250 m sur Paris & Petite Couronne.",
        "- `04_simulation_lvt_et_redistribution.png` : Masse foncière par département, gagnants/perdants et progressivité Filosofi D1–D10.",
        "",
    ]

    report_path = report_dir / "phase3_complete_idf_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    summary = {
        "cama": cama_res,
        "apartments": {
            "n_appts": int(appts.height),
            "alpha_hab_by_ring": alpha_hab_by_ring,
            "c_coll_free_2020": float(m_appts_free.c_coll_2020_est_),
            "paris_land_share_med_pct": ls_paris_med,
            "paris_psol_med_eur_m2": psol_paris_med,
            "building_coefficients": app_b,
        },
        "continuity": cont_summary,
        "lvt_simulation": lvt_summary,
    }
    with (report_dir / "phase3_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Phase 3 complete -> %s", report_path)
    return report_path
