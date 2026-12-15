"""Phase 0 quantitative diagnostic audit for Île-de-France DVF (2014-2026 S1).

Produces:
- `reports/phase0/phase0_audit_report.md`: comprehensive statistical tables and methodological
  diagnostics (volumes, spatial selection bias of TAB, maison/appartement overlap zones,
  repeat sales, cadastral matching quality, surface concordance).
- 5 publication-ready figures in `reports/phase0/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from lvt_idf.config import ProjectConfig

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


def _fmt_int(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{round(v):,}".replace(",", " ")


def _fmt_float(v: float | None, dec: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.{dec}f}".replace(",", " ")


def _df_to_markdown(df: pl.DataFrame) -> str:
    cols = df.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for r in df.iter_rows():
        cells = []
        for val in r:
            if isinstance(val, int):
                cells.append(_fmt_int(val))
            elif isinstance(val, float):
                cells.append(_fmt_float(val, 1))
            else:
                cells.append(str(val) if val is not None else "—")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _plot_annual_volumes_and_prices(df: pl.DataFrame, out_dir: Path) -> Path:
    core_segs = ["appartement_simple", "maison_simple", "tab_explicite", "terrain_nu_urbain"]
    labels = {
        "appartement_simple": "Appartements simples",
        "maison_simple": "Maisons simples",
        "tab_explicite": "Terrains à bâtir (AB)",
        "terrain_nu_urbain": "Terrains nus urbains (S/J/AG)",
    }
    colors = {
        "appartement_simple": "#1f77b4",
        "maison_simple": "#d62728",
        "tab_explicite": "#2ca02c",
        "terrain_nu_urbain": "#ff7f0e",
    }

    # Restrict to complete years 2014-2025 for volume comparison (note 2026 S1 separately)
    ann_vol = (
        df.filter(pl.col("segment").is_in(core_segs) & (pl.col("annee") <= 2025))
        .group_by(["annee", "segment"])
        .len()
        .sort("annee")
    )

    # Price medians across 2014-2026
    ann_price = (
        df.filter(pl.col("segment").is_in(core_segs))
        .group_by(["annee", "segment"])
        .agg(
            pl.col("prix_m2_bati").median().alias("med_prix_bati"),
            pl.col("prix_m2_terrain").median().alias("med_prix_terrain"),
        )
        .sort("annee")
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Housing volumes
    ax = axes[0]
    for seg in ["appartement_simple", "maison_simple"]:
        sub = ann_vol.filter(pl.col("segment") == seg)
        ax.plot(sub["annee"], sub["len"] / 1000.0, marker="o", lw=2, color=colors[seg], label=labels[seg])
    ax.set_title("A. Volumes annuels — Logements (2014–2025)")
    ax.set_xlabel("Année")
    ax.set_ylabel("Transactions (milliers)")
    ax.legend(frameon=False)

    # Panel B: Bare land volumes
    ax = axes[1]
    for seg in ["tab_explicite", "terrain_nu_urbain"]:
        sub = ann_vol.filter(pl.col("segment") == seg)
        ax.plot(sub["annee"], sub["len"], marker="s", lw=2, color=colors[seg], label=labels[seg])
    ax.set_title("B. Volumes annuels — Terrains nus (2014–2025)")
    ax.set_xlabel("Année")
    ax.set_ylabel("Transactions")
    ax.legend(frameon=False)

    # Panel C: Indexed median prices (Base 100 = 2015)
    ax = axes[2]
    for seg, col_p in [
        ("appartement_simple", "med_prix_bati"),
        ("maison_simple", "med_prix_bati"),
        ("tab_explicite", "med_prix_terrain"),
    ]:
        sub = ann_price.filter(pl.col("segment") == seg).drop_nulls(subset=[col_p])
        base_rows = sub.filter(pl.col("annee") == 2015)
        if base_rows.height == 0:
            continue
        base_val = float(base_rows[col_p][0])
        ax.plot(
            sub["annee"],
            100.0 * sub[col_p].to_numpy() / base_val,
            marker="o",
            lw=2,
            color=colors[seg],
            label=f"{labels[seg]} ({'bâti' if 'bati' in col_p else 'terrain'})",
        )
    ax.axhline(100, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.axvspan(2022, 2024.5, color="gray", alpha=0.12, label="Choc taux 2022–2024")
    ax.set_title("C. Indice des prix médians au m² (Base 100 = 2015)")
    ax.set_xlabel("Année")
    ax.set_ylabel("Indice (2015 = 100)")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out_path = out_dir / "01_volumes_et_cycle_prix.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_spatial_gradient(df: pl.DataFrame, out_dir: Path) -> Path:
    geo = df.filter(pl.col("dist_cbd_km").is_not_null() & (pl.col("dist_cbd_km") <= 65.0)).with_columns(
        ((pl.col("dist_cbd_km") / 2.5).floor() * 2.5 + 1.25).alias("dist_bin")
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: Price per m² built (Appartements vs Maisons)
    ax = axes[0]
    for seg, label, color in [
        ("appartement_simple", "Appartements (€/m² bâti)", "#1f77b4"),
        ("maison_simple", "Maisons (€/m² bâti)", "#d62728"),
    ]:
        sub = (
            geo.filter(pl.col("segment") == seg)
            .group_by("dist_bin")
            .agg(
                pl.col("prix_m2_bati").median().alias("med"),
                pl.col("prix_m2_bati").quantile(0.25).alias("q25"),
                pl.col("prix_m2_bati").quantile(0.75).alias("q75"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= 30)
            .sort("dist_bin")
        )
        ax.plot(sub["dist_bin"], sub["med"], lw=2.2, color=color, label=label)
        ax.fill_between(sub["dist_bin"], sub["q25"], sub["q75"], color=color, alpha=0.14)
    ax.set_title("A. Gradient spatial — Prix au m² bâti (médiane & IQR)")
    ax.set_xlabel("Distance à Notre-Dame / Châtelet (km)")
    ax.set_ylabel("€/m² bâti")
    ax.legend(frameon=False)

    # Panel B: Price per m² land (Maisons total/land vs TAB vs Terrains nus urbains)
    ax = axes[1]
    for seg, label, color in [
        ("maison_simple", "Maisons (prix total / m² terrain)", "#d62728"),
        ("tab_explicite", "Terrains à bâtir AB (€/m² terrain)", "#2ca02c"),
        ("terrain_nu_urbain", "Terrains nus urbains S/J/AG (€/m²)", "#ff7f0e"),
    ]:
        sub = (
            geo.filter(pl.col("segment") == seg)
            .group_by("dist_bin")
            .agg(
                pl.col("prix_m2_terrain").median().alias("med"),
                pl.col("prix_m2_terrain").quantile(0.25).alias("q25"),
                pl.col("prix_m2_terrain").quantile(0.75).alias("q75"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= 25)
            .sort("dist_bin")
        )
        ax.plot(sub["dist_bin"], sub["med"], lw=2.2, color=color, label=label)
        ax.fill_between(sub["dist_bin"], sub["q25"], sub["q75"], color=color, alpha=0.14)
    ax.set_yscale("log")
    ax.set_title("B. Gradient spatial — Prix au m² de terrain (échelle log)")
    ax.set_xlabel("Distance à Notre-Dame / Châtelet (km)")
    ax.set_ylabel("€/m² de terrain (log)")
    ax.legend(frameon=False)

    plt.tight_layout()
    out_path = out_dir / "02_gradient_spatial_cbd.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_tab_selection_bias(df: pl.DataFrame, out_dir: Path) -> Path:
    geo = df.filter(pl.col("dist_cbd_km").is_not_null() & (pl.col("dist_cbd_km") <= 70.0))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Normalized distance distribution (selection bias of TAB!)
    ax = axes[0]
    bins = np.linspace(0, 70, 36)
    for seg, label, color in [
        ("appartement_simple", "Appartements", "#1f77b4"),
        ("maison_simple", "Maisons simples", "#d62728"),
        ("tab_explicite", "Terrains à bâtir (AB)", "#2ca02c"),
        ("terrain_nu_urbain", "Terrains nus urbains (S/J/AG)", "#ff7f0e"),
    ]:
        vals = geo.filter(pl.col("segment") == seg)["dist_cbd_km"].to_numpy()
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=2.2, color=color, label=label)
    ax.set_title("A. Biais de sélection spatial : densité par distance au CBD")
    ax.set_xlabel("Distance à Châtelet (km)")
    ax.set_ylabel("Densité de probabilité")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Share of each segment by department
    ax = axes[1]
    deps = ["75", "92", "93", "94", "78", "91", "95", "77"]
    segs = ["appartement_simple", "maison_simple", "tab_explicite", "terrain_nu_urbain"]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    labels = ["Appartements", "Maisons", "TAB (AB)", "Terrains nus urbains"]

    dep_seg = (
        df.filter(pl.col("segment").is_in(segs))
        .group_by(["code_departement", "segment"])
        .len()
    )
    bottom = np.zeros(len(deps))
    totals = np.array(
        [
            dep_seg.filter(pl.col("code_departement") == d)["len"].sum()
            for d in deps
        ],
        dtype=float,
    )
    for seg, col, lab in zip(segs, colors, labels):
        vals = np.array(
            [
                dep_seg.filter((pl.col("code_departement") == d) & (pl.col("segment") == seg))["len"].sum()
                for d in deps
            ],
            dtype=float,
        )
        shares = np.where(totals > 0, 100.0 * vals / totals, 0.0)
        ax.bar(deps, shares, bottom=bottom, color=col, label=lab, alpha=0.88)
        bottom += shares
    ax.set_title("B. Composition des transactions par département (%)")
    ax.set_xlabel("Département (du centre vers la grande couronne)")
    ax.set_ylabel("Part des transactions (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "03_biais_selection_tab.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_coexistence_zones(df: pl.DataFrame, out_dir: Path) -> Path:
    """Map 1km grid cells showing where Maisons + Appartements and Maisons + TAB coexist."""
    geo = df.filter(pl.col("grid_1km_x").is_not_null())
    cells = (
        geo.group_by(["grid_1km_x", "grid_1km_y"])
        .agg(
            (pl.col("segment") == "maison_simple").sum().alias("n_maison"),
            (pl.col("segment") == "appartement_simple").sum().alias("n_appart"),
            (pl.col("segment") == "tab_explicite").sum().alias("n_tab"),
            (pl.col("segment") == "terrain_nu_urbain").sum().alias("n_nu_urb"),
            pl.col("x_l93").mean().alias("x_km"),
            pl.col("y_l93").mean().alias("y_km"),
        )
        .with_columns(
            (pl.col("x_km") / 1000.0).alias("x_km"),
            (pl.col("y_km") / 1000.0).alias("y_km"),
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Panel A: Maisons + TAB overlap (calibration domain)
    ax = axes[0]
    m_only = cells.filter((pl.col("n_maison") >= 5) & (pl.col("n_tab") < 3))
    m_tab = cells.filter((pl.col("n_maison") >= 5) & (pl.col("n_tab") >= 3))
    ax.scatter(m_only["x_km"], m_only["y_km"], s=4, c="#cccccc", alpha=0.6, label=f"Maisons ≥5 sans TAB ({m_only.height:,} km²)")
    ax.scatter(m_tab["x_km"], m_tab["y_km"], s=8, c="#2ca02c", alpha=0.85, label=f"Maisons ≥5 & TAB ≥3 ({m_tab.height:,} km²)")
    ax.set_title("A. Coexistence Maisons + TAB (mailles 1×1 km)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    # Panel B: Maisons + Appartements overlap (over-identification continuity test domain!)
    ax = axes[1]
    a_only = cells.filter((pl.col("n_appart") >= 10) & (pl.col("n_maison") < 10))
    m_app = cells.filter((pl.col("n_maison") >= 10) & (pl.col("n_appart") >= 10))
    m_no_a = cells.filter((pl.col("n_maison") >= 10) & (pl.col("n_appart") < 10))
    ax.scatter(m_no_a["x_km"], m_no_a["y_km"], s=4, c="#e0e0e0", alpha=0.5, label=f"Pavillonnaire pur ({m_no_a.height:,} km²)")
    ax.scatter(a_only["x_km"], a_only["y_km"], s=8, c="#1f77b4", alpha=0.85, label=f"Collectif pur ({a_only.height:,} km²)")
    ax.scatter(m_app["x_km"], m_app["y_km"], s=8, c="#9467bd", alpha=0.85, label=f"Mixte Maisons≥10 & Apparts≥10 ({m_app.height:,} km²)")
    ax.set_title("B. Coexistence Maisons + Appartements (domaine de sur-identification)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    plt.tight_layout()
    out_path = out_dir / "04_zones_coexistence_spatiale.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_data_quality(df: pl.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Panel A: Exact cadastral parcel match rate by year
    ax = axes[0]
    match_yr = (
        df.group_by("annee")
        .agg(
            (pl.col("geo_match_level") == "parcelle_exacte").mean().alias("pct_exact"),
            (pl.col("geo_match_level") != "non_geolocalise").mean().alias("pct_any"),
        )
        .sort("annee")
    )
    ax.plot(match_yr["annee"], 100.0 * match_yr["pct_exact"], marker="o", lw=2, label="Parcelle exacte (Cadastre 2026)")
    ax.plot(match_yr["annee"], 100.0 * match_yr["pct_any"], marker="s", lw=2, ls="--", label="Parcelle exacte + fallback section")
    ax.set_ylim(75, 101)
    ax.set_title("A. Taux d'appariement cadastral par année (2014–2026)")
    ax.set_xlabel("Année de mutation")
    ax.set_ylabel("Taux d'appariement (%)")
    ax.legend(frameon=False)

    # Panel B: Ratio surface_terrain_dvf / surface_cadastrale_totale for mono-parcelle maisons
    ax = axes[1]
    ratio_df = (
        df.filter(
            (pl.col("segment") == "maison_simple")
            & pl.col("is_mono_parcelle")
            & pl.col("surface_cadastrale_totale").is_not_null()
            & (pl.col("surface_cadastrale_totale") > 0)
            & (pl.col("surface_terrain_dvf") > 0)
        )
        .with_columns((pl.col("surface_terrain_dvf") / pl.col("surface_cadastrale_totale")).alias("ratio"))
        .filter((pl.col("ratio") >= 0.5) & (pl.col("ratio") <= 1.5))
    )
    ax.hist(ratio_df["ratio"].to_numpy(), bins=60, color="#2ca02c", alpha=0.75)
    ax.axvline(1.0, color="black", ls="--", lw=1.2)
    ax.set_title("B. Validation déduplication : Surface terrain DVF / Cadastre")
    ax.set_xlabel("Ratio surface_terrain_dvf / surface_cadastrale (maisons mono-parcelle)")
    ax.set_ylabel("Nombre de mutations")

    plt.tight_layout()
    out_path = out_dir / "05_qualite_cadastre_et_surfaces.png"
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def run_phase0_audit(cfg: ProjectConfig) -> Path:
    """Compute all Phase 0 audit tables, generate diagnostic figures, and write markdown report."""
    processed_dir = cfg.path("processed")
    report_dir = cfg.path("reports_phase0")

    df = pl.read_parquet(processed_dir / "dvf_idf_mutations.parquet")
    with (processed_dir / "dvf_idf_waterfall.json").open("r", encoding="utf-8") as f:
        wf = json.load(f)

    logger.info("Generating Phase 0 diagnostic figures...")
    _plot_annual_volumes_and_prices(df, report_dir)
    _plot_spatial_gradient(df, report_dir)
    _plot_tab_selection_bias(df, report_dir)
    _plot_coexistence_zones(df, report_dir)
    _plot_data_quality(df, report_dir)

    # Table 1: Segment summary
    seg_tbl = (
        df.group_by("segment")
        .agg(
            pl.len().alias("N_mutations"),
            (100.0 * pl.len() / df.height).alias("Part_%"),
            pl.col("valeur_fonciere").median().alias("Prix_med_EUR"),
            pl.col("surface_bati_residentiel").filter(pl.col("surface_bati_residentiel") > 0).median().alias("Surf_bati_med"),
            pl.col("surface_terrain_dvf").filter(pl.col("surface_terrain_dvf") > 0).median().alias("Surf_terr_med"),
            pl.col("prix_m2_bati").median().alias("Prix_m2_bati_med"),
            pl.col("prix_m2_terrain").median().alias("Prix_m2_terr_med"),
            pl.col("dist_cbd_km").median().alias("Dist_CBD_med_km"),
            (100.0 * (pl.col("geo_match_level") == "parcelle_exacte").mean()).alias("Match_cad_%"),
        )
        .sort("N_mutations", descending=True)
    )

    # Table 2: Volumes by department for the 4 core analytical segments
    core_segs = ["appartement_simple", "maison_simple", "tab_explicite", "terrain_nu_urbain", "terrain_agricole_naturel"]
    dep_order = ["75", "92", "93", "94", "78", "91", "95", "77"]
    dep_rows = []
    for dep in dep_order:
        sub = df.filter(pl.col("code_departement") == dep)
        row = {"Dep": dep}
        for s in core_segs:
            row[s] = int(sub.filter(pl.col("segment") == s).height)
        sub_tab = sub.filter(pl.col("segment") == "tab_explicite")
        sub_m = sub.filter(pl.col("segment") == "maison_simple")
        row["TAB_med_EUR_m2"] = float(sub_tab["prix_m2_terrain"].median()) if sub_tab.height > 0 else None
        row["Maison_med_EUR_m2_bati"] = float(sub_m["prix_m2_bati"].median()) if sub_m.height > 0 else None
        dep_rows.append(row)
    dep_tbl = pl.DataFrame(dep_rows)

    # Table 3: Ring-level selection bias & spatial coverage (1 km grid & communes)
    ring_order = ["paris", "petite_couronne", "grande_couronne"]
    ring_rows = []
    for ring in ring_order:
        sub = df.filter(pl.col("couronne") == ring)
        n_com = sub.select(pl.col("code_commune").n_unique()).item()
        n_com_tab = sub.filter(pl.col("segment") == "tab_explicite").select(pl.col("code_commune").n_unique()).item()
        n_com_nu = sub.filter(pl.col("segment").is_in(["tab_explicite", "terrain_nu_urbain"])).select(pl.col("code_commune").n_unique()).item()
        grid = sub.filter(pl.col("grid_1km_x").is_not_null()).group_by(["grid_1km_x", "grid_1km_y"]).agg(
            (pl.col("segment") == "maison_simple").sum().alias("nm"),
            (pl.col("segment") == "appartement_simple").sum().alias("na"),
            (pl.col("segment") == "tab_explicite").sum().alias("nt"),
        )
        n_cells_m = grid.filter(pl.col("nm") >= 5).height
        n_cells_m_tab = grid.filter((pl.col("nm") >= 5) & (pl.col("nt") >= 3)).height
        n_cells_m_app = grid.filter((pl.col("nm") >= 10) & (pl.col("na") >= 10)).height
        ring_rows.append(
            {
                "Couronne": ring,
                "Communes": int(n_com),
                "Communes_avec_TAB": int(n_com_tab),
                "Communes_avec_Nu_Urb": int(n_com_nu),
                "Km2_Maisons>=5": int(n_cells_m),
                "Km2_Maisons>=5_et_TAB>=3": int(n_cells_m_tab),
                "Km2_Mixte_M>=10_A>=10": int(n_cells_m_app),
            }
        )
    ring_tbl = pl.DataFrame(ring_rows)

    # Table 4: Annual summary (2014-2026 S1)
    ann_tbl = (
        df.group_by("annee")
        .agg(
            (pl.col("segment") == "appartement_simple").sum().alias("Apparts"),
            (pl.col("segment") == "maison_simple").sum().alias("Maisons"),
            (pl.col("segment") == "tab_explicite").sum().alias("TAB_AB"),
            (pl.col("segment") == "terrain_nu_urbain").sum().alias("Nu_Urbain"),
            pl.col("prix_m2_bati").filter(pl.col("segment") == "appartement_simple").median().alias("Appart_med_EUR_m2"),
            pl.col("prix_m2_bati").filter(pl.col("segment") == "maison_simple").median().alias("Maison_med_EUR_m2"),
            pl.col("prix_m2_terrain").filter(pl.col("segment") == "tab_explicite").median().alias("TAB_med_EUR_m2"),
            (100.0 * (pl.col("geo_match_level") == "parcelle_exacte").mean()).alias("Cadastre_exact_%"),
        )
        .sort("annee")
    )

    # Repeat sales & surface concordance checks
    maisons_mono = df.filter((pl.col("segment") == "maison_simple") & pl.col("is_mono_parcelle"))
    n_repeat_parcels = (
        maisons_mono.filter(pl.col("n_ventes_maison_parcelle") >= 2)
        .select(pl.col("id_parcelle").n_unique())
        .item()
    )
    n_repeat_tx = maisons_mono.filter(pl.col("n_ventes_maison_parcelle") >= 2).height

    surf_check = maisons_mono.filter(
        pl.col("surface_cadastrale_totale").is_not_null() & (pl.col("surface_cadastrale_totale") > 0)
    ).with_columns((pl.col("surface_terrain_dvf") / pl.col("surface_cadastrale_totale")).alias("ratio"))
    pct_within_5 = 100.0 * float(surf_check.select(((pl.col("ratio") >= 0.95) & (pl.col("ratio") <= 1.05)).mean()).item())
    pct_exact_match = 100.0 * float(df.select((pl.col("geo_match_level") == "parcelle_exacte").mean()).item())
    pct_any_geo = 100.0 * float(df.select((pl.col("geo_match_level") != "non_geolocalise").mean()).item())

    # Write markdown report
    md_lines = [
        "# Phase 0 — Audit quantitatif DVF & Cadastre en Île-de-France (2014–2026 S1)",
        "",
        "## 1. Comptabilité de filtrage (Waterfall)",
        f"- **Lignes brutes DGFiP (IDF, 2014–2026 S1)** : {_fmt_int(wf['raw_rows'])}",
        f"- **Mutations brutes** : {_fmt_int(wf['raw_mutations'])}",
        f"- **Mutations `Vente` valides (`5 000 € ≤ prix ≤ 50 M€`)** : {_fmt_int(wf['vente_valid_price_mutations'])}",
        f"- **Géolocalisation Lambert-93 (`EPSG:2154`)** : **{pct_exact_match:.1f} %** sur parcelle cadastrale exacte, **{pct_any_geo:.1f} %** au total avec fallback section.",
        f"- **Validation de la déduplication foncière** : sur les maisons individuelles mono-parcelle appariées au cadastre, **{pct_within_5:.1f} %** ont un ratio `surface_terrain_dvf / surface_cadastrale` compris entre `0,95` et `1,05`.",
        f"- **Ventes répétées (*repeat sales*)** : **{_fmt_int(n_repeat_parcels)} parcelles** de maisons mono-parcelle vendues ≥ 2 fois sur la période (**{_fmt_int(n_repeat_tx)} transactions**).",
        "",
        "### Répartition brute par `nature_mutation`",
        _df_to_markdown(
            pl.DataFrame(
                [{"Nature": k, "Mutations": v} for k, v in wf["mutations_by_nature"].items()]
            )
        ),
        "",
        "## 2. Taxonomie économique des ventes (`segment`)",
        _df_to_markdown(seg_tbl),
        "",
        "## 3. Structure territoriale par département",
        _df_to_markdown(dep_tbl),
        "",
        "## 4. Biais de sélection spatial des terrains à bâtir & domaines de sur-identification",
        _df_to_markdown(ring_tbl),
        "",
        "## 5. Dynamique annuelle et cycle immobilier (2014–2026 S1)",
        _df_to_markdown(ann_tbl),
        "",
        "## 6. Figures diagnostiques générées",
        "- `01_volumes_et_cycle_prix.png` : Volumes annuels et indice des prix médians (base 100 = 2015).",
        "- `02_gradient_spatial_cbd.png` : Gradient de prix au m² bâti et au m² terrain selon la distance à Châtelet.",
        "- `03_biais_selection_tab.png` : Biais de sélection spatial des TAB vs maisons/appartements.",
        "- `04_zones_coexistence_spatiale.png` : Cartes des mailles 1×1 km de coexistence (Maisons+TAB et Maisons+Appartements).",
        "- `05_qualite_cadastre_et_surfaces.png` : Appariement cadastral par année et concordance des surfaces DVF/Cadastre.",
        "",
    ]

    report_path = report_dir / "phase0_audit_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Phase 0 audit report written to %s", report_path)
    return report_path
