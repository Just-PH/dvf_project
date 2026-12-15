"""Phase 2 full benchmark: Joint Model M3, GBDT M4, Spatial Conformal UQ, PLU RDD, and ECB Rates."""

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

from lvt_idf.analysis.ecb_transmission import analyze_ecb_transmission
from lvt_idf.analysis.phase1_experiments import _prepare_samples
from lvt_idf.analysis.plu_boundary_rdd import compute_plu_boundary_rdd
from lvt_idf.config import ProjectConfig
from lvt_idf.models.phase1_baselines import (
    M1ResidualSpatialModel,
    M2BuildersModel,
    compute_iaao_metrics,
)
from lvt_idf.models.phase2_joint import (
    M3JointLandModel,
    M4GBDTBenchmark,
    compute_spatial_conformal_intervals,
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


def _attach_ecb_to_panel(panel: pl.DataFrame, ecb_path: Path) -> pl.DataFrame:
    ecb = pl.read_parquet(ecb_path)
    cols_to_drop = [c for c in ecb.columns if c not in ("annee", "mois", "trimestre") and c in panel.columns]
    if cols_to_drop:
        panel = panel.drop(cols_to_drop)
    return panel.join(
        ecb.drop("trimestre"),
        on=["annee", "mois"],
        how="left",
    )


def _run_cv_joint_benchmark(
    houses: pl.DataFrame,
    tabs: pl.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Evaluate M1, M2, M3 variants, and M4 GBDT strictly on identical 5 km spatial block CV folds."""
    folds_h = houses["cv_fold"].to_numpy()
    folds_t = tabs["cv_fold"].to_numpy()
    n_h, n_t = houses.height, tabs.height

    model_keys = [
        "M1_2000_lin",
        "M2_houses_clean",
        "M3_joint_strict",
        "M3_joint_ipw",
        "M3_joint_shift",
        "M4_tab_only_gbdt",
        "M4_joint_gbdt",
    ]
    oof_tab: dict[str, np.ndarray] = {k: np.full(n_t, np.nan) for k in model_keys}
    oof_house_p: dict[str, np.ndarray] = {k: np.full(n_h, np.nan) for k in model_keys}
    oof_house_vl: dict[str, np.ndarray] = {k: np.full(n_h, np.nan) for k in model_keys}
    extra: dict[str, dict[str, list]] = {
        k: {"c2020": [], "delta_tab": [], "gamma_h0": [], "gamma_t0": []} for k in model_keys
    }

    for fold in range(5):
        logger.info("--- Spatial Block CV Fold %d / 5 ---", fold + 1)
        tr_h = houses.filter(pl.Series(folds_h != fold))
        va_h = houses.filter(pl.Series(folds_h == fold))
        tr_t = tabs.filter(pl.Series(folds_t != fold))
        va_t = tabs.filter(pl.Series(folds_t == fold))

        idx_t = np.flatnonzero(folds_t == fold)
        idx_h = np.flatnonzero(folds_h == fold)

        # 1. M1 Residual (Phase 1 reference, without Filosofi)
        m1 = M1ResidualSpatialModel(c_2020=2000.0, depreciation_mode="linear_age", include_amenities=False).fit(tr_h)
        oof_tab["M1_2000_lin"][idx_t] = m1.predict_land_value(va_t)
        oof_house_vl["M1_2000_lin"][idx_h] = m1.predict_land_value(va_h)

        # 2. M2 Houses-only Builder's Model (clean: BDNB + DPE + PLU, NO Filosofi sorting bias)
        m2 = M2BuildersModel(anchor_c_2020=1760.0, include_amenities=False).fit(tr_h)
        oof_tab["M2_houses_clean"][idx_t] = m2.predict_land_value(va_t)
        oof_house_vl["M2_houses_clean"][idx_h] = m2.predict_land_value(va_h)
        oof_house_p["M2_houses_clean"][idx_h] = m2.predict_total_price(va_h)
        extra["M2_houses_clean"]["c2020"].append(m2.c_2020_est_)

        # 3. M3 Joint Strict (Houses + TAB, unweighted TAB, delta_tab = 0)
        m3_s = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=False, allow_tab_shift=False).fit(tr_h, tr_t)
        oof_tab["M3_joint_strict"][idx_t] = m3_s.predict_land_value(va_t, as_tab=True)
        oof_house_vl["M3_joint_strict"][idx_h] = m3_s.predict_land_value(va_h, as_tab=False)
        oof_house_p["M3_joint_strict"][idx_h] = m3_s.predict_total_price(va_h)
        extra["M3_joint_strict"]["c2020"].append(m3_s.c_2020_est_)
        extra["M3_joint_strict"]["gamma_h0"].append(float(m3_s.gamma_h_[0]))
        extra["M3_joint_strict"]["gamma_t0"].append(float(m3_s.gamma_t_[0]))

        # 4. M3 Joint IPW (IPW selection-bias correction on TAB, delta_tab = 0)
        m3_ipw = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, allow_tab_shift=False).fit(tr_h, tr_t)
        oof_tab["M3_joint_ipw"][idx_t] = m3_ipw.predict_land_value(va_t, as_tab=True)
        oof_house_vl["M3_joint_ipw"][idx_h] = m3_ipw.predict_land_value(va_h, as_tab=False)
        oof_house_p["M3_joint_ipw"][idx_h] = m3_ipw.predict_total_price(va_h)
        extra["M3_joint_ipw"]["c2020"].append(m3_ipw.c_2020_est_)
        extra["M3_joint_ipw"]["gamma_h0"].append(float(m3_ipw.gamma_h_[0]))
        extra["M3_joint_ipw"]["gamma_t0"].append(float(m3_ipw.gamma_t_[0]))

        # 5. M3 Joint + Serviced-TAB Shift (measures explicit viabilisation/TAB premium delta_tab)
        m3_sh = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, allow_tab_shift=True).fit(tr_h, tr_t)
        oof_tab["M3_joint_shift"][idx_t] = m3_sh.predict_land_value(va_t, as_tab=True)
        oof_house_vl["M3_joint_shift"][idx_h] = m3_sh.predict_land_value(va_h, as_tab=False)
        oof_house_p["M3_joint_shift"][idx_h] = m3_sh.predict_total_price(va_h)
        extra["M3_joint_shift"]["c2020"].append(m3_sh.c_2020_est_)
        extra["M3_joint_shift"]["delta_tab"].append(m3_sh.delta_tab_)
        extra["M3_joint_shift"]["gamma_h0"].append(float(m3_sh.gamma_h_[0]))
        extra["M3_joint_shift"]["gamma_t0"].append(float(m3_sh.gamma_t_[0]))

        # 6. M4 GBDT TAB-only (pure non-parametric bare-land interpolation without houses)
        m4_t = M4GBDTBenchmark().fit(tr_t, tr_t["valeur_fonciere"].to_numpy())
        oof_tab["M4_tab_only_gbdt"][idx_t] = m4_t.predict_land_value(va_t)

        # 7. M4 GBDT Joint (trained on TAB + M3_joint_ipw-implied house land values)
        tr_h_vl_imp = tr_h["valeur_fonciere"].to_numpy() - m3_ipw.predict_structure_value(tr_h)
        pos_h = tr_h_vl_imp > 10_000.0
        common_cols = [
            "x_l93",
            "y_l93",
            "dist_cbd_km",
            "surface_terrain_dvf",
            "annee",
            "trimestre",
            "fr_mortgage_lag4m",
            "dist_rail_heavy_m",
            "dist_metro_m",
            "compacite",
            "plu_typezone",
        ]
        tr_h_pos = tr_h.filter(pl.Series(pos_h)).select(common_cols)
        tr_all = pl.concat([tr_h_pos, tr_t.select(common_cols)], how="vertical")
        y_all = np.concatenate([tr_h_vl_imp[pos_h], tr_t["valeur_fonciere"].to_numpy()])
        # Equal total weight between houses and TAB
        sw_all = np.concatenate(
            [
                np.full(tr_h_pos.height, 0.5 / max(tr_h_pos.height, 1)),
                np.full(tr_t.height, 0.5 / max(tr_t.height, 1)),
            ]
        )
        m4_j = M4GBDTBenchmark().fit(tr_all, y_all, sample_weight=sw_all)
        oof_tab["M4_joint_gbdt"][idx_t] = m4_j.predict_land_value(va_t)
        oof_house_vl["M4_joint_gbdt"][idx_h] = m4_j.predict_land_value(va_h)

    y_tab_true = tabs["valeur_fonciere"].to_numpy()
    y_house_true = houses["valeur_fonciere"].to_numpy()
    rings_t = tabs["couronne"].to_numpy()

    out: dict[str, dict[str, Any]] = {}
    for k in model_keys:
        tm_all = compute_iaao_metrics(y_tab_true, oof_tab[k])
        tm_pc = compute_iaao_metrics(y_tab_true[rings_t == "petite_couronne"], oof_tab[k][rings_t == "petite_couronne"])
        tm_gc = compute_iaao_metrics(y_tab_true[rings_t == "grande_couronne"], oof_tab[k][rings_t == "grande_couronne"])
        hm = compute_iaao_metrics(y_house_true, oof_house_p[k]) if np.isfinite(oof_house_p[k]).any() else None
        conf = compute_spatial_conformal_intervals(y_tab_true, oof_tab[k], folds_t, groups=rings_t)

        out[k] = {
            "tab_all": tm_all,
            "tab_petite_couronne": tm_pc,
            "tab_grande_couronne": tm_gc,
            "house_total": hm,
            "conformal": conf,
            "c2020_mean": float(np.mean(extra[k]["c2020"])) if extra[k]["c2020"] else None,
            "delta_tab_mean": float(np.mean(extra[k]["delta_tab"])) if extra[k]["delta_tab"] else 0.0,
            "gamma_h0_mean": float(np.mean(extra[k]["gamma_h0"])) if extra[k]["gamma_h0"] else None,
            "gamma_t0_mean": float(np.mean(extra[k]["gamma_t0"])) if extra[k]["gamma_t0"] else None,
            "oof_tab": oof_tab[k],
            "oof_house_vl": oof_house_vl[k],
        }
        logger.info(
            "[%s] TAB CV -> Ratio=%.3f | MdAPE=%.1f%% | COD=%.1f%% | PRD=%.3f | PRB=%+.3f || PC COD=%.1f%% | GC COD=%.1f%%",
            k,
            tm_all["median_ratio"],
            tm_all["mdape_pct"],
            tm_all["cod_pct"],
            tm_all["prd"],
            tm_all["prb"],
            tm_pc["cod_pct"],
            tm_gc["cod_pct"],
        )

    return out


def _plot_model_comparison(tabs: pl.DataFrame, bench: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    y_true_m2 = tabs["prix_m2_terrain"].to_numpy()
    surf = tabs["surface_terrain_dvf"].to_numpy()
    dist = tabs["dist_cbd_km"].to_numpy()

    specs = [
        ("M2_houses_clean", "M2 Maisons seules (sans Filosofi)", "#d62728"),
        ("M3_joint_ipw", "M3 Joint Maisons+TAB (IPW)", "#1f77b4"),
        ("M4_tab_only_gbdt", "M4 GBDT TAB seuls", "#ff7f0e"),
        ("M4_joint_gbdt", "M4 GBDT Joint", "#2ca02c"),
    ]

    # Panel A: Calibration curve log-log on held-out TAB
    ax = axes[0]
    bins_log = np.linspace(np.log10(30), np.log10(3000), 18)
    for k, label, col in specs:
        yp = bench[k]["oof_tab"] / surf
        bx, by = [], []
        for i in range(len(bins_log) - 1):
            m = (np.log10(y_true_m2) >= bins_log[i]) & (np.log10(y_true_m2) < bins_log[i + 1]) & np.isfinite(yp)
            if m.sum() >= 30:
                bx.append(np.median(y_true_m2[m]))
                by.append(np.median(yp[m]))
        ax.plot(bx, by, marker="o", lw=2.0, color=col, label=label)
    ax.plot([30, 3000], [30, 3000], "k--", lw=1.0, label="Parfait (y = x)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("A. Prédit vs Réel sur TAB hors-échantillon (5 km CV)")
    ax.set_xlabel("Prix réel TAB (€/m², log)")
    ax.set_ylabel("Prix prédit (€/m², log)")
    ax.legend(frameon=False, fontsize=8)

    # Panel B: Bias by distance to CBD
    ax = axes[1]
    d_bins = np.arange(5, 65, 5)
    for k, label, col in specs:
        ratios = bench[k]["oof_tab"] / tabs["valeur_fonciere"].to_numpy()
        bx, by = [], []
        for i in range(len(d_bins) - 1):
            m = (dist >= d_bins[i]) & (dist < d_bins[i + 1]) & np.isfinite(ratios)
            if m.sum() >= 40:
                bx.append(0.5 * (d_bins[i] + d_bins[i + 1]))
                by.append(np.median(ratios[m]))
        ax.plot(bx, by, marker="s", lw=2.0, color=col, label=label)
    ax.axhline(1.0, color="black", ls="--", lw=1.0)
    ax.axhspan(0.9, 1.1, color="green", alpha=0.08)
    ax.set_ylim(0.6, 1.4)
    ax.set_title("B. Ratio médian Prédit / Réel selon la distance à Paris")
    ax.set_xlabel("Distance à Châtelet (km)")
    ax.set_ylabel("Ratio médian Prédit / Réel")
    ax.legend(frameon=False, fontsize=8)

    # Panel C: IAAO COD & PRD bar comparison
    ax = axes[2]
    keys = ["M1_2000_lin", "M2_houses_clean", "M3_joint_strict", "M3_joint_ipw", "M3_joint_shift", "M4_tab_only_gbdt", "M4_joint_gbdt"]
    short = ["M1\nRés.", "M2\nMais.", "M3\nStrict", "M3\nIPW", "M3\nShift", "M4\nTAB", "M4\nJoint"]
    x = np.arange(len(keys))
    cods = [bench[k]["tab_all"]["cod_pct"] for k in keys]
    mdapes = [bench[k]["tab_all"]["mdape_pct"] for k in keys]
    w = 0.36
    ax.bar(x - w / 2, mdapes, w, color="#1f77b4", alpha=0.88, label="MdAPE (%)")
    ax.bar(x + w / 2, cods, w, color="#d62728", alpha=0.82, label="IAAO COD (%)")
    ax.axhline(20.0, color="green", ls="--", lw=1.0, label="Seuil IAAO COD (20 %)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_title("C. Saut de précision & équité IAAO (M1 → M3/M4)")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    out = out_dir / "01_benchmark_m1_m2_m3_m4.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_plu_rdd(rdd_df: pl.DataFrame, rdd_res: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Classic RDD binned scatter around d = 0 (-500m to +500m)
    ax = axes[0]
    d = rdd_df["signed_dist_u_m"].to_numpy()
    p = rdd_df["prix_m2_terrain"].to_numpy()
    edges = np.linspace(-500, 500, 21)
    for side, col, label in [(-1, "#2ca02c", "Zones A / N (inconstructible)"), (1, "#1f77b4", "Zone U (constructible)")]:
        bx, by, q25, q75 = [], [], [], []
        for i in range(len(edges) - 1):
            mid = 0.5 * (edges[i] + edges[i + 1])
            if (side < 0 and mid >= 0) or (side > 0 and mid <= 0):
                continue
            m = (d >= edges[i]) & (d < edges[i + 1])
            if m.sum() >= 25:
                bx.append(mid)
                by.append(np.median(p[m]))
                q25.append(np.quantile(p[m], 0.25))
                q75.append(np.quantile(p[m], 0.75))
        ax.plot(bx, by, marker="o", lw=2.2, color=col, label=label)
        ax.fill_between(bx, q25, q75, color=col, alpha=0.15)
    ax.axvline(0.0, color="black", ls="--", lw=1.3, label="Frontière PLU (d = 0)")
    ax.set_yscale("log")
    ax.set_title("A. Discontinuité spatiale (RDD) à la frontière PLU U ↔ A/N")
    ax.set_xlabel("Distance signée à la frontière PLU (mètres : <0 en A/N, >0 en U)")
    ax.set_ylabel("Prix médian du terrain nu (€/m², échelle log)")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Estimated jump multiplier across bandwidths (commune-FE + clustered SE)
    ax = axes[1]
    bws = sorted(rdd_res.keys(), key=lambda s: rdd_res[s]["bandwidth_m"])
    x = np.arange(len(bws))
    jumps = [rdd_res[k]["tau_log_jump"] for k in bws]
    ses = [1.96 * rdd_res[k]["se_cluster"] for k in bws]
    labels = [f"±{rdd_res[k]['bandwidth_m']} m\n(N={rdd_res[k]['n_obs']:,})" for k in bws]
    ax.bar(x, jumps, yerr=ses, color="#1f77b4", alpha=0.85, capsize=5, edgecolor="black")
    for i, k in enumerate(bws):
        ax.text(i, jumps[i] + ses[i] + 0.08, f"×{rdd_res[k]['multiplier_u_vs_an']:.1f}", ha="center", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("B. Saut réglementaire Δ log(p_L) (effets fixes commune, IC 95 %)")
    ax.set_ylabel("Δ log(€/m²) à la frontière U vs A/N")

    plt.tight_layout()
    out = out_dir / "02_rdd_frontiere_plu.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_ecb_transmission(ts: pl.DataFrame, ecb_summary: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    q_labels = ts["quarter"].to_list()
    x = np.arange(len(q_labels))
    tick_idx = [i for i, q in enumerate(q_labels) if q.endswith("Q1")]
    tick_lab = [q_labels[i][:4] for i in tick_idx]

    # Panel A: Bare land index vs House index vs BT01 + Mortgage rate on right axis
    ax = axes[0]
    ax.plot(x, ts["land_idx_2020q1"], lw=2.4, color="#d62728", label="Foncier nu pur (M3, Base 100 = 2020Q1)")
    ax.plot(x, ts["house_idx_2020q1"], lw=1.8, color="#1f77b4", ls="--", label="Maisons prix total (€/m²)")
    ax.plot(x, ts["bt01_base100"], lw=1.8, color="#2ca02c", ls=":", label="Coût construction BT01")
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_lab, fontsize=8.5)
    ax.set_ylabel("Indice (2020Q1 = 100)")
    ax.set_title("A. Foncier nu, Maisons, BT01 & Taux crédit (2014–2026)")
    ax2 = ax.twinx()
    ax2.plot(x, ts["fr_mortgage_lag4m"], lw=1.8, color="black", alpha=0.65, label="Taux crédit immo FR (lag 4m, %)")
    ax2.plot(x, ts["ecb_dfr_lag4m"], lw=1.3, color="gray", ls="-.", alpha=0.75, label="Taux dépôt BCE (lag 4m, %)")
    ax2.set_ylabel("Taux d'intérêt (%)", color="black")
    ax2.spines["top"].set_visible(False)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.3, loc="upper left")

    # Panel B: YoY Bare land growth vs YoY mortgage rate change (scatter + regression line!)
    ax = axes[1]
    sub = ts.drop_nulls(subset=["d4_log_land", "d4_mortgage_lag4m"])
    dx = sub["d4_mortgage_lag4m"].to_numpy()
    dy_l = 100.0 * sub["d4_log_land"].to_numpy()
    dy_h = 100.0 * sub["d4_log_house"].to_numpy()
    ax.scatter(dx, dy_l, color="#d62728", alpha=0.8, s=36, label="Foncier nu Δ4 log(p_L) (%)")
    ax.scatter(dx, dy_h, color="#1f77b4", alpha=0.45, s=26, marker="^", label="Maisons Δ4 log(P) (%)")
    xs = np.linspace(dx.min(), dx.max(), 50)
    b_l = ecb_summary["yoy_land_on_mortgage_lag4m"]["semi_elasticity_per_1pp"]
    b_h = ecb_summary["yoy_house_on_mortgage_lag4m"]["semi_elasticity_per_1pp"]
    ax.plot(xs, 100.0 * (np.mean(sub["d4_log_land"].to_numpy()) + b_l * (xs - np.mean(dx))), color="#d62728", lw=2.2, label=f"Pente Foncier : {100*b_l:+.1f} % / +1pp")
    ax.plot(xs, 100.0 * (np.mean(sub["d4_log_house"].to_numpy()) + b_h * (xs - np.mean(dx))), color="#1f77b4", lw=1.8, ls="--", label=f"Pente Maisons : {100*b_h:+.1f} % / +1pp")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.axvline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("B. Transmission monétaire : Δ4 log prix vs Δ4 taux crédit")
    ax.set_xlabel("Variation annuelle taux crédit immo FR (pp, lag 4m)")
    ax.set_ylabel("Variation annuelle du prix (%)")
    ax.legend(frameon=False, fontsize=7.8)

    # Panel C: Raw vs Rate-neutralized bare land index (LVT base stabilization!)
    ax = axes[2]
    ax.plot(x, ts["land_idx_2020q1"], lw=2.2, color="#d62728", label="Foncier nu brut (valeur vénale)")
    ax.plot(x, ts["land_idx_rate_neutral"], lw=2.2, color="#1f77b4", ls="--", label="Foncier nu purgé des taux BCE")
    ax.axhline(100, color="black", lw=0.8, ls=":", alpha=0.5)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_lab, fontsize=8.5)
    ax.set_title("C. Assiette foncière brute vs purgée du cycle de taux")
    ax.set_ylabel("Indice (2020Q1 = 100)")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "03_transmission_bce_et_capitalisation.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_conformal_and_lot_spline(
    m3_full: M3JointLandModel,
    bench: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Lot-size spline comparison (House lot vs TAB lot)
    ax = axes[0]
    from lvt_idf.models.phase2_joint import lot_size_spline_basis

    s_grid = np.geomspace(100, 5000, 120)
    B = lot_size_spline_basis(s_grid)
    assert m3_full.gamma_h_ is not None and m3_full.gamma_t_ is not None
    # Unit price per m² relative to 500 m² plot: V_L(S)/S relative to V_L(500)/500
    rel_u_h = np.exp(B @ m3_full.gamma_h_) / (s_grid / 500.0)
    rel_u_t = np.exp(B @ m3_full.gamma_t_) / (s_grid / 500.0)
    ax.plot(s_grid, rel_u_h, lw=2.3, color="#1f77b4", label="Parcelles bâties (Maisons)")
    ax.plot(s_grid, rel_u_t, lw=2.3, color="#2ca02c", ls="--", label="Terrains à bâtir (TAB)")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.axvline(500.0, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_title("A. Rendements décroissants de la surface : €/m² relatif vs 500 m²")
    ax.set_xlabel("Surface de la parcelle (m², échelle log)")
    ax.set_ylabel("Prix unitaire (€/m²) relatif à une parcelle de 500 m²")
    ax.legend(frameon=False, fontsize=9)

    # Panel B: Conformal prediction coverage & multiplicative half-width (M3_joint_ipw vs M4_joint_gbdt)
    ax = axes[1]
    labels = ["M3 IPW\nPetite C.", "M3 IPW\nGrande C.", "M4 Joint\nPetite C.", "M4 Joint\nGrande C."]
    c80_mult = [
        bench["M3_joint_ipw"]["conformal"]["cov_80"]["by_group"]["petite_couronne"]["median_mult_factor"],
        bench["M3_joint_ipw"]["conformal"]["cov_80"]["by_group"]["grande_couronne"]["median_mult_factor"],
        bench["M4_joint_gbdt"]["conformal"]["cov_80"]["by_group"]["petite_couronne"]["median_mult_factor"],
        bench["M4_joint_gbdt"]["conformal"]["cov_80"]["by_group"]["grande_couronne"]["median_mult_factor"],
    ]
    c90_mult = [
        bench["M3_joint_ipw"]["conformal"]["cov_90"]["by_group"]["petite_couronne"]["median_mult_factor"],
        bench["M3_joint_ipw"]["conformal"]["cov_90"]["by_group"]["grande_couronne"]["median_mult_factor"],
        bench["M4_joint_gbdt"]["conformal"]["cov_90"]["by_group"]["petite_couronne"]["median_mult_factor"],
        bench["M4_joint_gbdt"]["conformal"]["cov_90"]["by_group"]["grande_couronne"]["median_mult_factor"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, [100 * (v - 1) for v in c80_mult], w, color="#1f77b4", alpha=0.88, label="IC Conformal 80 % (+X% borne sup)")
    ax.bar(x + w / 2, [100 * (v - 1) for v in c90_mult], w, color="#ff7f0e", alpha=0.85, label="IC Conformal 90 % (+X% borne sup)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("B. Incertitude parcellaire (Conformal Prediction spatiale 5 km)")
    ax.set_ylabel("Demi-largeur multiplicative (+% au-dessus de la prédiction)")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "04_conformal_et_non_linearite_surface.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _plot_rate_neutral_land_map(
    houses: pl.DataFrame,
    m3_full: M3JointLandModel,
    out_dir: Path,
) -> Path:
    """Plot the continuous rate-neutralized 2020Q1 bare land price field p_L(s) across IDF."""
    p500 = m3_full.predict_unit_land_price_ref500(
        houses, override_quarter="2020Q1", zero_rate_interaction=True
    )
    grid = (
        houses.select("grid_1km_x", "grid_1km_y", "x_l93", "y_l93")
        .with_columns(pl.Series("p500", p500))
        .group_by(["grid_1km_x", "grid_1km_y"])
        .agg(
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            pl.col("p500").median().alias("med_p500"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 3)
    )

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    sc = ax.scatter(
        grid["x_km"],
        grid["y_km"],
        c=np.log10(np.clip(grid["med_p500"].to_numpy(), 50.0, 4000.0)),
        cmap="viridis",
        s=10,
        alpha=0.92,
    )
    cbar = plt.colorbar(sc, ax=ax)
    ticks = [50, 100, 200, 500, 1000, 2000, 4000]
    cbar.set_ticks([np.log10(t) for t in ticks])
    cbar.set_ticklabels([f"{t} €/m²" for t in ticks])
    cbar.set_label("Foncier nu normalisé p_L(s) — parcelle 500 m², 2020Q1, taux BCE neutralisés")
    ax.set_title("Champ spatial continu du foncier nu en Île-de-France (M3 Joint IPW)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    plt.tight_layout()
    out = out_dir / "05_champ_spatial_foncier_nu_idf.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def run_phase2_experiments(cfg: ProjectConfig) -> Path:
    """Run full Phase 2 pipeline: ECB merge, M1-M4 spatial CV, Conformal UQ, PLU RDD, ECB transmission."""
    interim = cfg.path("interim")
    processed = cfg.path("processed")
    report_dir = cfg.path("reports_phase2")

    panel = pl.read_parquet(processed / "panel_idf_enriched.parquet")
    panel = _attach_ecb_to_panel(panel, interim / "ecb_rates_monthly.parquet")
    # Persist updated panel with ECB rates so Phase 3 reuses it seamlessly
    panel.write_parquet(processed / "panel_idf_enriched.parquet", compression="zstd")

    houses, tabs = _prepare_samples(panel)
    logger.info("Phase 2 samples: %s houses | %s explicit TAB", f"{houses.height:,}", f"{tabs.height:,}")

    # 1. Spatial Block CV Benchmark (M1, M2, M3 variants, M4 GBDT + Conformal Prediction)
    bench = _run_cv_joint_benchmark(houses, tabs)

    # 2. Fit full-sample M3_joint_ipw for clean quarterly index, lot spline, and continuous spatial field
    logger.info("Fitting full-sample M3_joint_ipw for quarterly bare-land index & spatial field...")
    m3_full = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, allow_tab_shift=False).fit(houses, tabs)
    q_land_idx = m3_full.quarterly_land_index()

    # 3. ECB Monetary Transmission & LVT Capitalization
    ecb_df = pl.read_parquet(interim / "ecb_rates_monthly.parquet")
    costs_df = pl.read_parquet(interim / "insee_construction_costs.parquet")
    ts_ecb, ecb_summary = analyze_ecb_transmission(
        q_land_idx, houses, ecb_df, costs_df, m3_full.named_land_coefficients()
    )

    # 4. PLU Boundary Spatial RDD (U vs A/N on bare land)
    rdd_df, rdd_results = compute_plu_boundary_rdd(panel, interim / "gpu_idf_zone_urba.parquet")

    # 5. Figures
    _plot_model_comparison(tabs, bench, report_dir)
    _plot_plu_rdd(rdd_df, rdd_results, report_dir)
    _plot_ecb_transmission(ts_ecb, ecb_summary, report_dir)
    _plot_conformal_and_lot_spline(m3_full, bench, report_dir)
    _plot_rate_neutral_land_map(houses, m3_full, report_dir)

    # 6. Markdown report
    def _tbl(headers: list[str], rows: list[list[str]]) -> str:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        lines.extend("| " + " | ".join(r) + " |" for r in rows)
        return "\n".join(lines)

    bench_rows = []
    for k in [
        "M1_2000_lin",
        "M2_houses_clean",
        "M3_joint_strict",
        "M3_joint_ipw",
        "M3_joint_shift",
        "M4_tab_only_gbdt",
        "M4_joint_gbdt",
    ]:
        r = bench[k]
        ta = r["tab_all"]
        tpc = r["tab_petite_couronne"]
        tgc = r["tab_grande_couronne"]
        bench_rows.append(
            [
                k,
                f"{ta['median_ratio']:.3f}",
                f"{ta['mdape_pct']:.1f} %",
                f"{ta['cod_pct']:.1f} %",
                f"{ta['prd']:.3f}",
                f"{ta['prb']:+.3f}",
                f"{tpc['mdape_pct']:.1f}% / {tpc['cod_pct']:.1f}%",
                f"{tgc['mdape_pct']:.1f}% / {tgc['cod_pct']:.1f}%",
                f"{r['c2020_mean']:.0f}" if r["c2020_mean"] else "—",
            ]
        )

    rdd_rows = []
    for bk in sorted(rdd_results, key=lambda s: rdd_results[s]["bandwidth_m"]):
        rr = rdd_results[bk]
        rdd_rows.append(
            [
                f"±{rr['bandwidth_m']} m",
                f"{rr['n_obs']:,}".replace(",", " "),
                str(rr["n_communes"]),
                f"{rr['med_eur_m2_u']:.0f} €",
                f"{rr['med_eur_m2_an']:.1f} €",
                f"{rr['tau_log_jump']:+.3f} (±{rr['se_cluster']:.3f})",
                f"×{rr['multiplier_u_vs_an']:.2f}",
            ]
        )

    cap_rows = [
        [
            f"{row['lvt_rate_pct']:.1f} % / an",
            f"{row['empirical_vl_change_pct']:+.1f} %",
            f"{row['perpetuity_vl_change_pct']:+.1f} %",
            f"{100*row['empirical_net_tax_base_share']:.1f} %",
            f"{100*row['perpetuity_net_tax_base_share']:.1f} %",
        ]
        for row in ecb_summary["lvt_capitalization"]
    ]

    conf_rows = []
    for mk in ("M3_joint_ipw", "M4_joint_gbdt"):
        for cov_k in ("cov_80", "cov_90"):
            c = bench[mk]["conformal"][cov_k]
            pc = c["by_group"]["petite_couronne"]
            gc = c["by_group"]["grande_couronne"]
            conf_rows.append(
                [
                    f"{mk} ({c['nominal_pct']}%)",
                    f"{c['empirical_coverage_pct']:.1f} %",
                    f"×{c['median_mult_factor']:.2f} (±{100*(c['median_mult_factor']-1):.0f}%)",
                    f"{pc['empirical_coverage_pct']:.1f}% (×{pc['median_mult_factor']:.2f})",
                    f"{gc['empirical_coverage_pct']:.1f}% (×{gc['median_mult_factor']:.2f})",
                ]
            )

    r_l = ecb_summary["yoy_land_on_mortgage_lag4m"]
    r_h = ecb_summary["yoy_house_on_mortgage_lag4m"]
    r_b = ecb_summary["yoy_bt01_on_mortgage_lag4m"]
    r_dfr = ecb_summary["yoy_land_on_ecb_dfr_lag4m"]
    sp_int = ecb_summary["spatial_rate_interactions_m3"]
    delta_sh_pct = 100.0 * (np.exp(bench["M3_joint_shift"]["delta_tab_mean"]) - 1.0)

    md = [
        "# Phase 2 — Modèle Joint M3, Benchmark M4, RDD Frontière PLU & Transmission BCE",
        "",
        "## 1. Benchmark multi-modèles sur TAB hors-échantillon (CV spatiale par blocs de 5×5 km)",
        _tbl(
            ["Modèle", "Med. Ratio", "MdAPE", "IAAO COD", "IAAO PRD", "IAAO PRB", "Petite C. (MdAPE/COD)", "Grande C. (MdAPE/COD)", "c_2020 (€/m²)"],
            bench_rows,
        ),
        "",
        f"- **Prime explicite terrain viabilisé/TAB (`M3_joint_shift`, $\\delta_{{\\text{{TAB}}}}$)** : **{delta_sh_pct:+.1f} %** (écart systématique entre un TAB nu libre de construction et le foncier sous-jacent d'une maison occupée).",
        "",
        "## 2. Quantification d'incertitude parcellaire (Mondrian Spatial Conformal Prediction)",
        _tbl(
            ["Modèle (IC nominal)", "Couverture empirique", "Facteur multiplicatif médian", "Petite Couronne", "Grande Couronne"],
            conf_rows,
        ),
        "",
        "## 3. Quasi-expérience : Discontinuité spatiale (RDD) à la frontière PLU (`Zone U` vs `Zones A / N`)",
        "Effets fixes commune + contrôles distance linéaire de chaque côté + $\\log(\\text{surface})$ + effets fixes année (SE clusterisés par commune) :",
        _tbl(
            ["Fenêtre", "N terrains nus", "Communes", "Médiane Zone U", "Médiane Zones A/N", "Δ log(p_L) (± SE)", "Multiplicateur U / (A,N)"],
            rdd_rows,
        ),
        "",
        "## 4. Contrôle & Transmission des taux directeurs BCE / crédit immobilier (`2014–2026 S1`)",
        f"- **Foncier nu pur (M3, $\\Delta_4 \\log p_L$ sur $\\Delta_4$ taux crédit FR lag 4m)** : **{100*r_l['semi_elasticity_per_1pp']:+.2f} % par +1 pp** (SE HAC = {100*r_l['se_hac']:.2f} %, t = {r_l['t_stat']:.2f}, $R^2$ = {r_l['r2']:.2f})",
        f"- **Maisons prix total ($\\Delta_4 \\log P$ sur $\\Delta_4$ taux crédit FR lag 4m)** : **{100*r_h['semi_elasticity_per_1pp']:+.2f} % par +1 pp** (SE HAC = {100*r_h['se_hac']:.2f} %, t = {r_h['t_stat']:.2f}, $R^2$ = {r_h['r2']:.2f})",
        f"- **Coût de construction BT01 ($\\Delta_4 \\log \\text{{BT01}}$ sur $\\Delta_4$ taux crédit FR)** : **{100*r_b['semi_elasticity_per_1pp']:+.2f} % par +1 pp** (SE HAC = {100*r_b['se_hac']:.2f} %, t = {r_b['t_stat']:.2f})",
        f"- **Foncier nu pur sur taux de dépôt BCE (`DFR` lag 4m)** : **{100*r_dfr['semi_elasticity_per_1pp']:+.2f} % par +1 pp** (SE HAC = {100*r_dfr['se_hac']:.2f} %, t = {r_dfr['t_stat']:.2f})",
        f"- **Hétérogénéité spatiale de transmission dans M3** : `rate × petite_couronne` = **{sp_int['rate_x_petite_couronne']:+.4f}** ; `rate × log_dist_cbd (std)` = **{sp_int['rate_x_log_dist_cbd']:+.4f}**.",
        "",
        "### Capitalisation implicite d'une LVT dans la valeur vénale du foncier",
        _tbl(
            ["Taux LVT annuel", "Baisse valeur foncière (empirique BCE)", "Baisse valeur foncière (perpétuité r=3,5%)", "Assiette nette (emp.)", "Assiette nette (perp.)"],
            cap_rows,
        ),
        "",
        "## 5. Figures générées (`reports/phase2/`)",
        "- `01_benchmark_m1_m2_m3_m4.png` : Comparaison M1, M2, M3 Joint et M4 GBDT sur TAB hors-échantillon.",
        "- `02_rdd_frontiere_plu.png` : Discontinuité spatiale (RDD) des prix fonciers à la frontière PLU U ↔ A/N.",
        "- `03_transmission_bce_et_capitalisation.png` : Cycle foncier vs maisons vs BT01, transmission taux BCE/crédit et assiette purgée des taux.",
        "- `04_conformal_et_non_linearite_surface.png` : Rendements décroissants de la surface parcellaire et intervalles Conformal Prediction.",
        "- `05_champ_spatial_foncier_nu_idf.png` : Champ spatial continu du foncier nu normalisé (500 m², 2020Q1, taux BCE neutralisés).",
        "",
    ]

    report_path = report_dir / "phase2_joint_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    summary = {
        "benchmark": {
            k: {mk: mv for mk, mv in v.items() if not mk.startswith("oof_")}
            for k, v in bench.items()
        },
        "plu_rdd": rdd_results,
        "ecb_transmission": ecb_summary,
    }
    with (report_dir / "phase2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save quarterly ECB+land time series for downstream analysis
    ts_ecb.write_parquet(processed / "quarterly_land_ecb_series.parquet", compression="zstd")
    logger.info("Phase 2 complete -> %s", report_path)
    return report_path
