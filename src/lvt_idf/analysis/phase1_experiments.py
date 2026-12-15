"""Phase 1 econometric & identification experiments on Île-de-France (Maisons -> blind TAB).

Answers four core scientific questions:
1. Blind external validation on ~35k+ held-out TAB (strict 5 km spatial block CV):
   How accurately do M1 (Residual) and M2 (Builder's Model, free vs BT01-anchored) recover
   bare land values when fitted ONLY on built houses? What are the IAAO COD/PRD/PRB scores?
2. Identifiability & Sensitivity:
   - What share of houses produce negative residual land values under M1 (c_2020 = 1600/2000/2400)?
   - How far do M1 and M2 diverge across space (epistemic disagreement map)?
   - Does the market alone identify c_S (`M2_free`), or is exogenous cost anchoring required?
   - How does Land Share evolve across the 2014-2026 rate shock (Clapp-Cohen-Lindenthal test)?
3. Non-monotone depreciation & DPE green value:
   Once bare land is separated, what is the exact vintage/heritage curve (pre-1914 -> 2025)
   and DPE A-G structure premium/discount?
4. Progressive data ablation & PLU zoning jump:
   What is the marginal gain of Cadastre/PLU, BDNB, DPE, and IDFM/Filosofi on *land* identification?
"""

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

from lvt_idf.config import ProjectConfig
from lvt_idf.models.phase1_baselines import (
    CONSTRUCTION_PERIODS,
    M1ResidualSpatialModel,
    M2BuildersModel,
    compute_iaao_metrics,
    compute_m1_residual_land_values,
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


def _prepare_samples(panel: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Extract clean geolocated Houses and Explicit TAB samples with 5 km spatial CV folds."""
    common_ok = (
        pl.col("x_l93").is_not_null()
        & pl.col("y_l93").is_not_null()
        & pl.col("cv_fold").is_not_null()
        & (pl.col("surface_terrain_dvf") >= 50.0)
        & (pl.col("surface_terrain_dvf") <= 20000.0)
    )
    houses = panel.filter(
        (pl.col("segment") == "maison_simple")
        & common_ok
        & (pl.col("surface_bati_maison") >= 20.0)
        & (pl.col("surface_bati_maison") <= 600.0)
        & (pl.col("valeur_fonciere") >= 30000.0)
        & (pl.col("valeur_fonciere") <= 5_000_000.0)
    )
    tabs = panel.filter(
        (pl.col("segment") == "tab_explicite")
        & common_ok
        & (pl.col("valeur_fonciere") >= 10000.0)
        & (pl.col("valeur_fonciere") <= 5_000_000.0)
    )
    return houses, tabs


def _run_spatial_cv_model(
    houses: pl.DataFrame,
    tabs: pl.DataFrame,
    model_factory,
    name: str,
) -> dict[str, Any]:
    """Fit model strictly on houses in train spatial folds; predict blindly on held-out houses & TAB."""
    n_h = houses.height
    n_t = tabs.height
    oof_tab_vl = np.full(n_t, np.nan, dtype=np.float64)
    oof_house_vl = np.full(n_h, np.nan, dtype=np.float64)
    oof_house_p = np.full(n_h, np.nan, dtype=np.float64)
    oof_house_p500 = np.full(n_h, np.nan, dtype=np.float64)

    gammas = []
    c_ests = []
    neg_pcts = []
    fold_betas = []
    fold_alphas = []

    folds_h = houses["cv_fold"].to_numpy()
    folds_t = tabs["cv_fold"].to_numpy()

    for fold in range(5):
        tr_h = houses.filter(pl.Series(folds_h != fold))
        va_h = houses.filter(pl.Series(folds_h == fold))
        va_t = tabs.filter(pl.Series(folds_t == fold))

        model = model_factory()
        model.fit(tr_h)

        idx_t = np.flatnonzero(folds_t == fold)
        idx_h = np.flatnonzero(folds_h == fold)

        oof_tab_vl[idx_t] = model.predict_land_value(va_t)
        oof_house_vl[idx_h] = model.predict_land_value(va_h)
        oof_house_p500[idx_h] = model.predict_unit_land_price_ref500(va_h)

        gammas.append(model.gamma_)
        if isinstance(model, M2BuildersModel):
            oof_house_p[idx_h] = model.predict_total_price(va_h)
            c_ests.append(model.c_2020_est_)
            fold_betas.append(model.building_coefficients())
            fold_alphas.append(model.land_coefficients())
        else:
            neg_pcts.append(model.pct_negative_train_)

    tab_metrics = compute_iaao_metrics(tabs["valeur_fonciere"].to_numpy(), oof_tab_vl)
    # Also evaluate TAB €/m² directly (identical ratios, clarifies unit price scale)
    house_metrics = (
        compute_iaao_metrics(houses["valeur_fonciere"].to_numpy(), oof_house_p)
        if np.isfinite(oof_house_p).any()
        else None
    )

    # Average building & land coefficients across 5 folds (+ std across folds = spatial stability!)
    beta_summary = {}
    if fold_betas:
        for k in fold_betas[0]:
            vals = [fb[k] for fb in fold_betas]
            beta_summary[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}

    alpha_summary = {}
    if fold_alphas:
        for k in fold_alphas[0]:
            if k.startswith("tps_"):
                continue
            vals = [fa[k] for fa in fold_alphas]
            alpha_summary[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}

    logger.info(
        "[%s] Blind TAB CV -> MedRatio=%.3f | MdAPE=%.1f%% | COD=%.1f%% | PRD=%.3f | PRB=%.3f | gamma=%.3f | c2020=%.0f",
        name,
        tab_metrics["median_ratio"],
        tab_metrics["mdape_pct"],
        tab_metrics["cod_pct"],
        tab_metrics["prd"],
        tab_metrics["prb"],
        float(np.mean(gammas)),
        float(np.mean(c_ests)) if c_ests else np.nan,
    )

    return {
        "name": name,
        "tab_metrics": tab_metrics,
        "house_metrics": house_metrics,
        "gamma_mean": float(np.mean(gammas)),
        "gamma_sd": float(np.std(gammas)),
        "c_2020_mean": float(np.mean(c_ests)) if c_ests else None,
        "c_2020_sd": float(np.std(c_ests)) if c_ests else None,
        "pct_negative_train": float(np.mean(neg_pcts)) if neg_pcts else 0.0,
        "beta_summary": beta_summary,
        "alpha_summary": alpha_summary,
        "oof_tab_vl": oof_tab_vl,
        "oof_house_vl": oof_house_vl,
        "oof_house_p500": oof_house_p500,
    }


def _plot_blind_tab_validation(
    tabs: pl.DataFrame,
    results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    y_true_m2 = tabs["prix_m2_terrain"].to_numpy()
    surf = tabs["surface_terrain_dvf"].to_numpy()
    dist = tabs["dist_cbd_km"].to_numpy()

    specs = [
        ("M1_2000_lin", "M1 Résiduel (2 000 €/m², dépr. lin.)", "#d62728"),
        ("M2_free", "M2 Builder's Model (c_S libre)", "#ff7f0e"),
        ("M2_anc_2000", "M2 Builder's Model (c_S = 2 000 €/m²)", "#1f77b4"),
    ]

    # Panel A: Binned predicted vs actual €/m² on held-out TAB (log-log)
    ax = axes[0]
    bins_log = np.linspace(np.log10(30), np.log10(3000), 18)
    for key, label, col in specs:
        yp_m2 = results[key]["oof_tab_vl"] / surf
        med_x, med_y = [], []
        for i in range(len(bins_log) - 1):
            m = (np.log10(y_true_m2) >= bins_log[i]) & (np.log10(y_true_m2) < bins_log[i + 1]) & np.isfinite(yp_m2)
            if m.sum() >= 30:
                med_x.append(np.median(y_true_m2[m]))
                med_y.append(np.median(yp_m2[m]))
        ax.plot(med_x, med_y, marker="o", lw=2.2, color=col, label=label)
    ax.plot([30, 3000], [30, 3000], "k--", lw=1.1, label="Parfait (y = x)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("A. Validation aveugle sur TAB (médiane par tranche)")
    ax.set_xlabel("Prix réel TAB (€/m² terrain, log)")
    ax.set_ylabel("Prix foncier prédit depuis Maisons (€/m², log)")
    ax.legend(frameon=False, fontsize=8)

    # Panel B: Median ratio (Predicted / Actual TAB) by distance to CBD -> spatial bias!
    ax = axes[1]
    d_bins = np.arange(5, 65, 5)
    for key, label, col in specs:
        ratios = results[key]["oof_tab_vl"] / tabs["valeur_fonciere"].to_numpy()
        bx, by = [], []
        for i in range(len(d_bins) - 1):
            m = (dist >= d_bins[i]) & (dist < d_bins[i + 1]) & np.isfinite(ratios)
            if m.sum() >= 40:
                bx.append(0.5 * (d_bins[i] + d_bins[i + 1]))
                by.append(np.median(ratios[m]))
        ax.plot(bx, by, marker="s", lw=2.2, color=col, label=label)
    ax.axhline(1.0, color="black", ls="--", lw=1.0)
    ax.axhspan(0.9, 1.1, color="green", alpha=0.08, label="Bande ±10 %")
    ax.set_title("B. Biais de calibration (Prédit / Réel TAB) vs Distance CBD")
    ax.set_xlabel("Distance à Châtelet (km)")
    ax.set_ylabel("Ratio médian Prédit / Réel")
    ax.set_ylim(0.5, 1.8)
    ax.legend(frameon=False, fontsize=8)

    # Panel C: IAAO metrics bar comparison (MdAPE & COD)
    ax = axes[2]
    all_keys = ["M1_1600_lin", "M1_2000_lin", "M1_2400_lin", "M2_free", "M2_anc_1600", "M2_anc_2000", "M2_anc_2400"]
    short_lab = ["M1\n1600", "M1\n2000", "M1\n2400", "M2\nlibre", "M2\n1600", "M2\n2000", "M2\n2400"]
    x_pos = np.arange(len(all_keys))
    mdapes = [results[k]["tab_metrics"]["mdape_pct"] for k in all_keys]
    cods = [results[k]["tab_metrics"]["cod_pct"] for k in all_keys]
    w = 0.36
    ax.bar(x_pos - w / 2, mdapes, w, label="MdAPE (%)", color="#1f77b4", alpha=0.88)
    ax.bar(x_pos + w / 2, cods, w, label="IAAO COD (%)", color="#d62728", alpha=0.82)
    ax.axhline(20.0, color="green", ls="--", lw=1.0, label="Seuil IAAO COD (20 %)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_lab, fontsize=8.5)
    ax.set_title("C. Précision & équité horizontale (TAB hors-échantillon)")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    out = out_dir / "01_validation_aveugle_tab.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_vintage_and_dpe(m2_res: dict[str, Any], out_dir: Path) -> Path:
    betas = m2_res["beta_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Construction period curve (ref = 1990_2004 -> 0%)
    ax = axes[0]
    p_names = [nm for nm, _, _ in CONSTRUCTION_PERIODS]
    p_labels = ["<1914", "1914–44", "1945–60", "1961–74", "1975–89", "1990–04\n(réf.)", "2005–14", "≥2015"]
    vals, sds = [], []
    for nm in p_names:
        if nm == "1990_2004":
            vals.append(0.0)
            sds.append(0.0)
        else:
            b = betas.get(f"period_{nm}", {"mean": np.nan, "sd": 0.0})
            vals.append(100.0 * (np.exp(b["mean"]) - 1.0))
            sds.append(100.0 * np.exp(b["mean"]) * b["sd"])
    x = np.arange(len(p_names))
    ax.errorbar(x, vals, yerr=sds, marker="o", lw=2.2, capsize=4, color="#1f77b4")
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=8.5)
    ax.set_title("A. Profil de dépréciation / effet patrimoine du bâti (M2 ancré)")
    ax.set_ylabel("Écart de valeur du bâti vs 1990–2004 (%)")
    ax.set_xlabel("Période de construction (BDNB)")

    # Panel B: DPE energy class gradient (ref = D -> 0%)
    ax = axes[1]
    dpe_lvls = ["A", "B", "C", "D", "E", "F", "G"]
    dpe_colors = ["#00994c", "#4eb352", "#9ccb3b", "#f4e500", "#f4a500", "#e66101", "#cc0000"]
    d_vals, d_sds = [], []
    for lvl in dpe_lvls:
        if lvl == "D":
            d_vals.append(0.0)
            d_sds.append(0.0)
        else:
            b = betas.get(f"dpe_{lvl}", {"mean": np.nan, "sd": 0.0})
            d_vals.append(100.0 * (np.exp(b["mean"]) - 1.0))
            d_sds.append(100.0 * np.exp(b["mean"]) * b["sd"])
    x2 = np.arange(len(dpe_lvls))
    ax.bar(x2, d_vals, yerr=d_sds, color=dpe_colors, edgecolor="black", alpha=0.85, capsize=3)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels([f"DPE {l}" + ("\n(réf.)" if l == "D" else "") for l in dpe_lvls], fontsize=9)
    ax.set_title("B. Valeur verte DPE sur le bâti à foncier contrôlé (M2 ancré)")
    ax.set_ylabel("Écart de valeur du bâti vs DPE D (%)")

    plt.tight_layout()
    out = out_dir / "02_courbe_age_et_dpe.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_negative_residuals_and_land_share(
    houses: pl.DataFrame,
    results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    dist = houses["dist_cbd_km"].to_numpy()
    prices = houses["valeur_fonciere"].to_numpy()
    years = houses["annee"].to_numpy()
    d_bins = np.arange(5, 65, 5)

    # Panel A: Share of negative M1 residuals by distance to CBD
    ax = axes[0]
    for c_val, col in [(1600, "#2ca02c"), (2000, "#1f77b4"), (2400, "#d62728")]:
        v_l, _ = compute_m1_residual_land_values(houses, c_2020=c_val, depreciation_mode="linear_age")
        bx, by = [], []
        for i in range(len(d_bins) - 1):
            m = (dist >= d_bins[i]) & (dist < d_bins[i + 1])
            if m.sum() >= 100:
                bx.append(0.5 * (d_bins[i] + d_bins[i + 1]))
                by.append(100.0 * np.mean(v_l[m] <= 0.0))
        ax.plot(bx, by, marker="o", lw=2.0, color=col, label=f"c_2020 = {c_val} €/m² (dépr. lin.)")
    ax.set_title("A. Part de résidus fonciers négatifs (M1) vs Distance CBD")
    ax.set_xlabel("Distance à Châtelet (km)")
    ax.set_ylabel("Maisons avec V_L ≤ 0 (%)")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Land share (V_L / P) vs distance to CBD: M1 vs M2_free vs M2_anchored
    ax = axes[1]
    vl_m1_raw, _ = compute_m1_residual_land_values(houses, c_2020=2000.0, depreciation_mode="linear_age")
    ls_series = [
        ("M1 brut (2 000 €/m²)", np.clip(vl_m1_raw / prices, -0.5, 1.0), "#d62728"),
        ("M2 libre", results["M2_free"]["oof_house_vl"] / prices, "#ff7f0e"),
        ("M2 ancré (2 000 €/m²)", results["M2_anc_2000"]["oof_house_vl"] / prices, "#1f77b4"),
    ]
    for label, ls, col in ls_series:
        bx, by = [], []
        for i in range(len(d_bins) - 1):
            m = (dist >= d_bins[i]) & (dist < d_bins[i + 1]) & np.isfinite(ls)
            if m.sum() >= 100:
                bx.append(0.5 * (d_bins[i] + d_bins[i + 1]))
                by.append(100.0 * np.median(ls[m]))
        ax.plot(bx, by, marker="s", lw=2.2, color=col, label=label)
    ax.set_title("B. Part du foncier (Land Share médian) vs Distance CBD")
    ax.set_xlabel("Distance à Châtelet (km)")
    ax.set_ylabel("Part du foncier V_L / Prix (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel C: Land share over the 2014-2026 cycle (Clapp-Cohen-Lindenthal procyclicality test!)
    ax = axes[2]
    yr_list = sorted(int(y) for y in np.unique(years))
    for label, ls, col in ls_series:
        by = [100.0 * np.median(ls[(years == y) & np.isfinite(ls)]) for y in yr_list]
        ax.plot(yr_list, by, marker="o", lw=2.0, color=col, label=label)
    ax.axvspan(2022, 2024.5, color="gray", alpha=0.12, label="Choc taux + inflation BT01")
    ax.set_title("C. Évolution du Land Share (2014–2026) — Test de procyclicité")
    ax.set_xlabel("Année")
    ax.set_ylabel("Land Share médian (%)")
    ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    out = out_dir / "03_residus_negatifs_et_land_share.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_epistemic_disagreement(
    houses: pl.DataFrame,
    results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    p500_m1 = results["M1_2000_lin"]["oof_house_p500"]
    p500_m2 = results["M2_anc_2000"]["oof_house_p500"]
    p500_m2f = results["M2_free"]["oof_house_p500"]

    # Relative epistemic gap (%) between M1_2000 and M2_anc_2000
    gap_m1_m2 = 100.0 * np.abs(p500_m2 - p500_m1) / np.maximum(0.5 * (p500_m1 + p500_m2), 1.0)
    # Relative gap between M2_free and M2_anc_2000 (pure anchoring uncertainty!)
    gap_anchor = 100.0 * np.abs(p500_m2f - p500_m2) / np.maximum(0.5 * (p500_m2f + p500_m2), 1.0)

    df_map = (
        houses.select("grid_1km_x", "grid_1km_y", "x_l93", "y_l93", "dist_cbd_km")
        .with_columns(
            pl.Series("gap_m1_m2", gap_m1_m2),
            pl.Series("gap_anchor", gap_anchor),
        )
        .group_by(["grid_1km_x", "grid_1km_y"])
        .agg(
            pl.col("x_l93").mean().alias("x_km"),
            pl.col("y_l93").mean().alias("y_km"),
            pl.col("gap_m1_m2").median().alias("med_gap"),
            pl.col("gap_anchor").median().alias("med_anchor"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 5)
        .with_columns((pl.col("x_km") / 1000.0).alias("x_km"), (pl.col("y_km") / 1000.0).alias("y_km"))
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    ax = axes[0]
    sc = ax.scatter(
        df_map["x_km"],
        df_map["y_km"],
        c=np.clip(df_map["med_gap"].to_numpy(), 0, 50),
        cmap="RdYlGn_r",
        s=9,
        alpha=0.9,
        vmin=0,
        vmax=50,
    )
    plt.colorbar(sc, ax=ax, label="Écart relatif médian |M2 − M1| (%)")
    ax.set_title("A. Désaccord épistémique M1 vs M2 ancré (mailles 1×1 km)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    ax = axes[1]
    ax.hist(np.clip(gap_m1_m2[np.isfinite(gap_m1_m2)], 0, 80), bins=50, density=True, alpha=0.65, color="#1f77b4", label="Écart M1 vs M2 ancré (2 000 €/m²)")
    ax.hist(np.clip(gap_anchor[np.isfinite(gap_anchor)], 0, 80), bins=50, density=True, alpha=0.55, color="#ff7f0e", label="Écart M2 libre vs M2 ancré (effet d'ancrage)")
    ax.axvline(15.0, color="green", ls="--", lw=1.2, label="Seuil accord robuste (15 %)")
    ax.set_title("B. Distribution de l'incertitude structurelle inter-modèles")
    ax.set_xlabel("Écart relatif entre estimateurs sur p_L(s) (%)")
    ax.set_ylabel("Densité")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "04_desaccord_inter_modeles_m1_m2.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_ablation_and_plu(
    ablation_rows: list[dict[str, Any]],
    m2_res: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Progressive data ablation on blind held-out TAB accuracy
    ax = axes[0]
    labels = [r["step"] for r in ablation_rows]
    mdapes = [r["tab_mdape"] for r in ablation_rows]
    cods = [r["tab_cod"] for r in ablation_rows]
    house_r2 = [100.0 * r["house_r2_log"] for r in ablation_rows]

    x = np.arange(len(labels))
    ax.plot(x, mdapes, marker="o", lw=2.2, color="#1f77b4", label="TAB hors-échantillon : MdAPE (%)")
    ax.plot(x, cods, marker="s", lw=2.2, color="#d62728", label="TAB hors-échantillon : IAAO COD (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax.set_title("A. Ablation : gain marginal des données sur le foncier nu (TAB)")
    ax.set_ylabel("Erreur / Dispersion (%) — plus bas = meilleur")
    ax2 = ax.twinx()
    ax2.plot(x, house_r2, marker="^", lw=1.8, ls="--", color="#2ca02c", label="Maisons : R² log-prix (%)")
    ax2.set_ylabel("R² log-prix Maisons (%)", color="#2ca02c")
    ax2.spines["top"].set_visible(False)

    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, frameon=False, fontsize=8, loc="center right")

    # Panel B: PLU zoning premium/discount on bare land price (ref = U)
    ax = axes[1]
    alphas = m2_res["alpha_summary"]
    zones = ["U", "AUc", "AUs", "N", "A"]
    z_labels = ["Zone U\n(réf.)", "AUc\n(à urbaniser)", "AUs\n(à urb. strict)", "Zone N\n(naturelle)", "Zone A\n(agricole)"]
    z_vals, z_sds = [], []
    for z in zones:
        if z == "U":
            z_vals.append(0.0)
            z_sds.append(0.0)
        else:
            a = alphas.get(f"plu_{z}", {"mean": np.nan, "sd": 0.0})
            z_vals.append(100.0 * (np.exp(a["mean"]) - 1.0))
            z_sds.append(100.0 * np.exp(a["mean"]) * a["sd"])
    x2 = np.arange(len(zones))
    bar_cols = ["#1f77b4", "#ff7f0e", "#ffbb78", "#2ca02c", "#8c564b"]
    ax.bar(x2, z_vals, yerr=z_sds, color=bar_cols, edgecolor="black", alpha=0.85, capsize=3)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels(z_labels, fontsize=8.5)
    ax.set_title("B. Décote réglementaire PLU sur le foncier (M2, à position fixe)")
    ax.set_ylabel("Écart de valeur foncière vs Zone U (%)")

    plt.tight_layout()
    out = out_dir / "05_ablation_donnees_et_plu_rdd.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def run_phase1_experiments(cfg: ProjectConfig) -> Path:
    """Run all Phase 1 econometric benchmarks, ablation, and generate figures + report."""
    processed = cfg.path("processed")
    report_dir = cfg.path("reports_phase1")

    panel = pl.read_parquet(processed / "panel_idf_enriched.parquet")
    houses, tabs = _prepare_samples(panel)
    logger.info(
        "Phase 1 samples ready: %s houses | %s explicit TAB (across 5 spatial blocks)",
        f"{houses.height:,}",
        f"{tabs.height:,}",
    )

    # Coverage diagnostics on houses & TAB
    cov = {
        "n_houses": int(houses.height),
        "n_tabs": int(tabs.height),
        "houses_bdnb_age_pct": 100.0 * float(houses["annee_construction_best"].is_not_null().mean()),
        "houses_dpe_pct": 100.0 * float(houses["dpe_classe_clean"].is_not_null().mean()),
        "houses_plu_pct": 100.0 * float(houses["plu_typezone"].is_not_null().mean()) if "plu_typezone" in houses.columns else 0.0,
        "tabs_plu_pct": 100.0 * float(tabs["plu_typezone"].is_not_null().mean()) if "plu_typezone" in tabs.columns else 0.0,
        "houses_filo_pct": 100.0 * float(houses["filo_rev_moy_ind"].is_not_null().mean()),
        "tabs_filo_pct": 100.0 * float(tabs["filo_rev_moy_ind"].is_not_null().mean()),
    }

    # --- 1. Main model comparison (M1 grid vs M2 free vs M2 anchored) ---
    model_specs = {
        "M1_1600_lin": lambda: M1ResidualSpatialModel(c_2020=1600.0, depreciation_mode="linear_age"),
        "M1_2000_lin": lambda: M1ResidualSpatialModel(c_2020=2000.0, depreciation_mode="linear_age"),
        "M1_2400_lin": lambda: M1ResidualSpatialModel(c_2020=2400.0, depreciation_mode="linear_age"),
        "M1_2000_dpe": lambda: M1ResidualSpatialModel(c_2020=2000.0, depreciation_mode="dpe_age"),
        "M1_2000_nodepr": lambda: M1ResidualSpatialModel(c_2020=2000.0, depreciation_mode="none"),
        "M2_free": lambda: M2BuildersModel(anchor_c_2020=None),
        "M2_anc_1600": lambda: M2BuildersModel(anchor_c_2020=1600.0),
        "M2_anc_2000": lambda: M2BuildersModel(anchor_c_2020=2000.0),
        "M2_anc_2400": lambda: M2BuildersModel(anchor_c_2020=2400.0),
    }

    results: dict[str, dict[str, Any]] = {}
    for key, factory in model_specs.items():
        results[key] = _run_spatial_cv_model(houses, tabs, factory, name=key)

    # --- 2. Progressive data ablation on M2_anc_2000 ---
    ablation_specs = [
        ("1. DVF seul", {"include_plu": False, "include_cadastre_shape": False, "include_amenities": False, "include_bdnb": False, "include_dpe": False}),
        ("2. +Cadastre/PLU", {"include_plu": True, "include_cadastre_shape": True, "include_amenities": False, "include_bdnb": False, "include_dpe": False}),
        ("3. +BDNB bâti", {"include_plu": True, "include_cadastre_shape": True, "include_amenities": False, "include_bdnb": True, "include_dpe": False}),
        ("4. +DPE", {"include_plu": True, "include_cadastre_shape": True, "include_amenities": False, "include_bdnb": True, "include_dpe": True}),
        ("5. +IDFM/Filosofi", {"include_plu": True, "include_cadastre_shape": True, "include_amenities": True, "include_bdnb": True, "include_dpe": True}),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for step_name, kwargs in ablation_specs:
        if step_name == "5. +IDFM/Filosofi":
            res_ab = results["M2_anc_2000"]
        else:
            res_ab = _run_spatial_cv_model(
                houses,
                tabs,
                lambda kw=kwargs: M2BuildersModel(anchor_c_2020=2000.0, **kw),
                name=f"Ablation {step_name}",
            )
        ablation_rows.append(
            {
                "step": step_name,
                "house_r2_log": res_ab["house_metrics"]["r2_log"],
                "house_mdape": res_ab["house_metrics"]["mdape_pct"],
                "tab_med_ratio": res_ab["tab_metrics"]["median_ratio"],
                "tab_mdape": res_ab["tab_metrics"]["mdape_pct"],
                "tab_cod": res_ab["tab_metrics"]["cod_pct"],
                "tab_prd": res_ab["tab_metrics"]["prd"],
                "gamma": res_ab["gamma_mean"],
            }
        )

    # --- 3. Save summary figures ---
    _plot_blind_tab_validation(tabs, results, report_dir)
    _plot_vintage_and_dpe(results["M2_anc_2000"], report_dir)
    _plot_negative_residuals_and_land_share(houses, results, report_dir)
    _plot_epistemic_disagreement(houses, results, report_dir)
    _plot_ablation_and_plu(ablation_rows, results["M2_anc_2000"], report_dir)

    # --- 4. Additional ring-level breakdown on M2_anc_2000 & M1_2000_lin ---
    prices_h = houses["valeur_fonciere"].to_numpy()
    p500_m1 = results["M1_2000_lin"]["oof_house_p500"]
    p500_m2 = results["M2_anc_2000"]["oof_house_p500"]
    gap_m1_m2 = 100.0 * np.abs(p500_m2 - p500_m1) / np.maximum(0.5 * (p500_m1 + p500_m2), 1.0)
    pct_agree_15 = 100.0 * float(np.nanmean(gap_m1_m2 <= 15.0))
    pct_disagree_30 = 100.0 * float(np.nanmean(gap_m1_m2 >= 30.0))

    # Build Markdown report
    def _tbl(headers: list[str], rows: list[list[str]]) -> str:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    comp_rows = []
    for k in model_specs:
        r = results[k]
        tm = r["tab_metrics"]
        hm = r["house_metrics"]
        comp_rows.append(
            [
                k,
                f"{r['c_2020_mean']:.0f}" if r["c_2020_mean"] else k.split("_")[1],
                f"{r['gamma_mean']:.3f}",
                f"{r['pct_negative_train']:.1f} %" if k.startswith("M1") else "0.0 %",
                f"{tm['median_ratio']:.3f}",
                f"{tm['mdape_pct']:.1f} %",
                f"{tm['cod_pct']:.1f} %",
                f"{tm['prd']:.3f}",
                f"{tm['prb']:+.3f}",
                f"{hm['r2_log']:.3f}" if hm else "—",
            ]
        )

    ab_rows_md = [
        [
            a["step"],
            f"{a['house_r2_log']:.4f}",
            f"{a['house_mdape']:.1f} %",
            f"{a['tab_med_ratio']:.3f}",
            f"{a['tab_mdape']:.1f} %",
            f"{a['tab_cod']:.1f} %",
            f"{a['tab_prd']:.3f}",
            f"{a['gamma']:.3f}",
        ]
        for a in ablation_rows
    ]

    # Ring-level blind TAB performance for M2_anc_2000
    ring_rows_md = []
    for ring in ["petite_couronne", "grande_couronne"]:
        m_t = (tabs["couronne"] == ring).to_numpy()
        m_h = (houses["couronne"] == ring).to_numpy()
        tm_m1 = compute_iaao_metrics(tabs["valeur_fonciere"].to_numpy()[m_t], results["M1_2000_lin"]["oof_tab_vl"][m_t])
        tm_m2 = compute_iaao_metrics(tabs["valeur_fonciere"].to_numpy()[m_t], results["M2_anc_2000"]["oof_tab_vl"][m_t])
        ls_med = 100.0 * float(np.nanmedian(results["M2_anc_2000"]["oof_house_vl"][m_h] / prices_h[m_h]))
        ring_rows_md.append(
            [
                ring,
                f"{int(m_t.sum()):,}".replace(",", " "),
                f"{ls_med:.1f} %",
                f"{tm_m1['median_ratio']:.3f} / {tm_m1['mdape_pct']:.1f}%",
                f"{tm_m2['median_ratio']:.3f} / {tm_m2['mdape_pct']:.1f}%",
                f"{tm_m2['cod_pct']:.1f} %",
                f"{tm_m2['prd']:.3f}",
            ]
        )

    # Structural parameter summary (M2_anc_2000)
    betas = results["M2_anc_2000"]["beta_summary"]
    alphas = results["M2_anc_2000"]["alpha_summary"]
    param_rows = []
    for k in [
        "period_pre_1914",
        "period_1914_1944",
        "period_1945_1960",
        "period_1961_1974",
        "period_1975_1989",
        "period_2005_2014",
        "period_post_2015",
        "dpe_A",
        "dpe_B",
        "dpe_C",
        "dpe_E",
        "dpe_F",
        "dpe_G",
        "mat_pierre",
        "mat_meuliere",
        "bati_patrimonial",
        "has_dependance",
    ]:
        if k in betas:
            b = betas[k]
            pct = 100.0 * (np.exp(b["mean"]) - 1.0)
            param_rows.append([k, f"{b['mean']:+.3f} (±{b['sd']:.3f})", f"{pct:+.1f} %"])

    plu_rows = []
    for z in ["plu_AUc", "plu_AUs", "plu_N", "plu_A", "log_dist_rail", "log_rev_moy", "log_pop_dens", "is_qpv"]:
        if z in alphas:
            a = alphas[z]
            pct = 100.0 * (np.exp(a["mean"]) - 1.0) if z.startswith("plu_") or z == "is_qpv" else np.nan
            plu_rows.append(
                [z, f"{a['mean']:+.3f} (±{a['sd']:.3f})", f"{pct:+.1f} %" if np.isfinite(pct) else "élasticité std"]
            )

    md = [
        "# Phase 1 — Enrichissement & Premiers Tests d'Identifiabilité (Maisons → Validation aveugle TAB)",
        "",
        "## 1. Échantillon enrichi & couverture des sources open data",
        f"- **Maisons individuelles (`maison_simple`)** : {cov['n_houses']:,} transactions".replace(",", " "),
        f"- **Terrains à bâtir explicites (`tab_explicite`, hors-échantillon)** : {cov['n_tabs']:,} transactions".replace(",", " "),
        f"- **Couverture BDNB année de construction (Maisons)** : **{cov['houses_bdnb_age_pct']:.1f} %**",
        f"- **Couverture DPE observé (Maisons)** : **{cov['houses_dpe_pct']:.1f} %**",
        f"- **Couverture zonage PLU GPU** : **{cov['houses_plu_pct']:.1f} %** (Maisons) / **{cov['tabs_plu_pct']:.1f} %** (TAB)",
        f"- **Couverture Filosofi 200 m** : **{cov['houses_filo_pct']:.1f} %** (Maisons) / **{cov['tabs_filo_pct']:.1f} %** (TAB)",
        "- **Protocole de validation** : **CV spatiale par blocs de 5×5 km** (5 folds stratifiés par couronne). Tous les modèles sont entraînés **exclusivement sur les maisons bâties** et évalués à l'aveugle sur les **TAB des blocs tenus à l'écart**.",
        "",
        "## 2. Benchmark M1 (Résiduel) vs M2 (Builder's Model libre & ancré)",
        _tbl(
            ["Modèle", "c_2020 (€/m²)", "γ (élasticité surf.)", "V_L ≤ 0 (train)", "TAB Med. Ratio", "TAB MdAPE", "TAB COD (IAAO)", "TAB PRD", "TAB PRB", "Maisons R² log"],
            comp_rows,
        ),
        "",
        f"- **Accord épistémique inter-modèles (`M1_2000_lin` vs `M2_anc_2000`)** : **{pct_agree_15:.1f} %** des maisons ont un écart ≤ 15 % sur le prix foncier normalisé $p_L(s)$ ; **{pct_disagree_30:.1f} %** divergent de ≥ 30 %.",
        f"- **Test d'identifiabilité sans ancrage (`M2_free`)** : estimé librement sur les seules maisons bâties, le coût implicite de construction est **c_2020 = {results['M2_free']['c_2020_mean']:.0f} ± {results['M2_free']['c_2020_sd']:.0f} €/m²**.",
        "",
        "## 3. Performance par couronne (Petite vs Grande Couronne)",
        _tbl(
            ["Couronne", "N TAB", "Land Share méd. (M2)", "M1 Ratio / MdAPE", "M2 ancré Ratio / MdAPE", "M2 COD", "M2 PRD"],
            ring_rows_md,
        ),
        "",
        "## 4. Ablation progressive des sources de données (sur `M2_anc_2000`)",
        _tbl(
            ["Étape d'enrichissement", "Maisons R² log", "Maisons MdAPE", "TAB Med. Ratio", "TAB MdAPE", "TAB COD", "TAB PRD", "γ"],
            ab_rows_md,
        ),
        "",
        "## 5. Paramètres structurels estimés (`M2_anc_2000`, moyenne ± écart-type sur 5 folds spatiaux)",
        "### A. Contribution du bâti (âge/patrimoine, DPE, matériaux)",
        _tbl(["Variable bâti", "β (± sd folds)", "Impact multiplicatif sur V_B"], param_rows),
        "",
        "### B. Fondamentaux du foncier (zonage PLU & aménités)",
        _tbl(["Variable foncier", "α (± sd folds)", "Impact sur p_L(s)"], plu_rows),
        "",
        "## 6. Figures générées (`reports/phase1/`)",
        "- `01_validation_aveugle_tab.png` : Prédiction aveugle sur TAB, biais par distance au CBD et scores IAAO.",
        "- `02_courbe_age_et_dpe.png` : Courbe non monotone de dépréciation/patrimoine et valeur verte DPE.",
        "- `03_residus_negatifs_et_land_share.png` : Résidus négatifs M1, Land Share spatial et test de procyclicité 2014–2026.",
        "- `04_desaccord_inter_modeles_m1_m2.png` : Carte et distribution de l'incertitude épistémique M1 vs M2.",
        "- `05_ablation_donnees_et_plu_rdd.png` : Gain marginal des données sur le foncier nu et décote réglementaire PLU.",
        "",
    ]

    report_path = report_dir / "phase1_identification_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    # Save machine-readable JSON summary (without giant numpy arrays)
    summary_json = {
        "coverage": cov,
        "models": {
            k: {mk: mv for mk, mv in v.items() if not mk.startswith("oof_")}
            for k, v in results.items()
        },
        "ablation": ablation_rows,
        "epistemic_m1_m2": {"pct_agree_15": pct_agree_15, "pct_disagree_30": pct_disagree_30},
    }
    with (report_dir / "phase1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    logger.info("Phase 1 report written to %s", report_path)
    return report_path
