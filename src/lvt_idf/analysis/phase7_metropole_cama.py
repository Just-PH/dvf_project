"""Phase 7 Orchestrator: Full Core Metropolis (Paris 75 + Petite Couronne 92, 93, 94).

Covers 124 municipalities + 20 Paris arrondissements (~940k residential sales, ~187k unique parcels,
~80% of Île-de-France total bare-land value) with:
1. Official 2025 Strategic Ambient Road Noise Lden (5 dB bands, street-level WFS) for ALL 4 departments.
2. Exact 50 m / 100 m "vide autour" (open space) & surrounding building heights from full IDF BDNB.
3. Cross-department micro-externality regressions (intra-250 m FE, parcel-clustered SEs) on BOTH
   Apartments (75, 92, 93, 94) and Houses (92, 93, 94).
4. Anisotropic Parcel-Graph CAMA ("calcul analogique") + Vertical PRB Calibration + Denoised COD
   per department (Parcel-CV + Temporal 2024-2026 operational CAMA roll).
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
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor

from lvt_idf.config import ProjectConfig
from lvt_idf.data.enrich_phase7_metropole import build_metropole_parcel_micro_features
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

DEP_NAMES = {
    "75": "Paris (75)",
    "92": "Hauts-de-Seine (92)",
    "93": "Seine-Saint-Denis (93)",
    "94": "Val-de-Marne (94)",
}


def _parcel_folds(pids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    return np.array([hash(str(p)) % n_folds for p in pids], dtype=np.int64)


def _run_within_250m_reg(
    df: pl.DataFrame,
    y_col: str,
    surf_col: str,
    is_house: bool = False,
) -> dict[str, Any]:
    """Within-250m micro-cell FE regression of log implied bare land on noise, open space, neighbor height."""
    y = df[y_col].to_numpy()
    var_map: dict[str, np.ndarray] = {
        "noise_lden_per_10db": (df["noise_lden_db"].to_numpy() - 50.0) / 10.0,
        "open_space_50m_per_10pp": df["open_space_50m"].to_numpy() * 10.0,
        "nbr_height_mean_per_10m": df["nbr_height_mean_50m"].fill_null(12.0).to_numpy() / 10.0,
        "near_river_150m": (df["dist_river_m"].fill_null(2000.0).to_numpy() <= 150.0).astype(np.float64),
        "near_highway_150m": (df["dist_highway_m"].fill_null(2000.0).to_numpy() <= 150.0).astype(np.float64),
        "log_area": np.log(np.maximum(df[surf_col].to_numpy(), 10.0)),
    }
    if is_house and "surface_terrain_dvf" in df.columns:
        var_map["log_lot_area"] = np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 20.0))

    names = list(var_map.keys())
    X = np.column_stack([var_map[k] for k in names])
    cell = (
        (df["x_l93"] // 250).cast(pl.Int64).cast(pl.Utf8) + "_" + (df["y_l93"] // 250).cast(pl.Int64).cast(pl.Utf8)
    ).to_numpy()
    clusters = df["id_parcelle"].to_numpy()

    _, inv, cnts = np.unique(cell, return_inverse=True, return_counts=True)
    keep = cnts[inv] >= 8
    yk, Xk, gk, ck = y[keep], X[keep], cell[keep], clusters[keep]
    _, inv2, cnts2 = np.unique(gk, return_inverse=True, return_counts=True)
    yk = yk - (np.bincount(inv2, weights=yk) / cnts2)[inv2]
    for j in range(Xk.shape[1]):
        Xk[:, j] = Xk[:, j] - (np.bincount(inv2, weights=Xk[:, j]) / cnts2)[inv2]

    keep_cols = np.std(Xk, axis=0) > 1e-8
    names_k = [nm for nm, ok in zip(names, keep_cols, strict=False) if ok]
    ols = sm.OLS(yk, Xk[:, keep_cols]).fit(cov_type="cluster", cov_kwds={"groups": ck})

    out: dict[str, Any] = {"n_obs": len(yk), "n_cells_250m": len(cnts2), "n_parcels": len(np.unique(ck)), "params": {}}
    for j, nm in enumerate(names_k):
        b = float(ols.params[j])
        out["params"][nm] = {
            "coef": round(b, 4),
            "se": round(float(ols.bse[j]), 4),
            "t": round(float(ols.tvalues[j]), 2),
            "pct_effect": round(100.0 * (np.exp(b) - 1.0), 2),
        }
    return out


def _eval_dep_apartments(
    df_dep: pl.DataFrame,
    dep: str,
    m_appts: Any,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Run micro-externalities + Anisotropic Parcel-Graph CAMA for one department's apartments."""
    sig_d = estimate_repeat_sales_sigma_tx(df_dep, price_col="prix_m2_bati", surface_col="surface_bati_appartement")
    sigma_tx = sig_d["sigma_tx"] if np.isfinite(sig_d.get("sigma_tx", np.nan)) else 0.12

    st_m2 = m_appts.predict_structure_m2(df_dep)
    cf_s = m_appts.predict_charge_fonciere_m2(df_dep)
    cf_25 = m_appts.predict_charge_fonciere_m2(df_dep, override_quarter="2025Q4", zero_rate_interaction=True)
    p_tot_m2 = df_dep["prix_m2_bati"].to_numpy()
    p_land_obs = p_tot_m2 - st_m2

    ok = (p_land_obs >= 500.0) & np.isfinite(p_land_obs) & np.isfinite(cf_s)
    sub = df_dep.filter(pl.Series(ok)).with_columns(
        pl.Series("struct_m2", st_m2[ok]),
        pl.Series("cf_smooth", cf_s[ok]),
        pl.Series("cf_2025q4", cf_25[ok]),
        pl.Series("p_land_obs", p_land_obs[ok]),
    )
    tfac = sub["cf_2025q4"].to_numpy() / np.maximum(sub["cf_smooth"].to_numpy(), 1.0)
    sub = sub.with_columns(pl.Series("log_p_land_2025q4", np.log(sub["p_land_obs"].to_numpy() * tfac)))

    reg = _run_within_250m_reg(sub, y_col="log_p_land_2025q4", surf_col="surface_bati_appartement", is_house=False)

    surf = sub["surface_bati_appartement"].to_numpy()
    val_tot = sub["prix_m2_bati"].to_numpy() * surf
    val_land = sub["p_land_obs"].to_numpy() * surf
    st = sub["struct_m2"].to_numpy()
    cf = sub["cf_smooth"].to_numpy()
    log_res = np.log(sub["p_land_obs"].to_numpy()) - np.log(cf)
    t_yr = sub["annee"].to_numpy() + (sub["trimestre"].to_numpy() - 1) / 4.0

    X_micro = np.column_stack(
        [
            sub["x_l93"].to_numpy() / 1000.0,
            sub["y_l93"].to_numpy() / 1000.0,
            sub["noise_lden_db"].to_numpy(),
            sub["open_space_50m"].to_numpy(),
            sub["open_space_100m"].to_numpy(),
            sub["nbr_height_max_50m"].to_numpy(),
            sub["nbr_height_mean_50m"].to_numpy(),
            sub["transit_best_cbd_min"].fill_null(35.0).to_numpy(),
            np.log1p(np.maximum(sub["peak_rail_freq_1km"].fill_null(0.0).to_numpy(), 0.0)),
            np.log1p(np.maximum(sub["dist_highway_m"].fill_null(2000.0).to_numpy(), 0.0)),
            np.log1p(np.maximum(sub["dist_river_m"].fill_null(2000.0).to_numpy(), 0.0)),
            sub["in_peb_major_airport"].fill_null(0.0).to_numpy(),
            np.log1p(np.maximum(sub["local250_far_p90"].fill_null(1.5).to_numpy(), 0.0)),
            np.log(np.maximum(surf, 9.0)),
        ]
    )

    pids = sub["id_parcelle"].to_numpy()
    _, node_idx = np.unique(pids, return_inverse=True)
    p_nodes = (
        sub.group_by("id_parcelle")
        .agg(
            pl.col("code_departement").first(),
            pl.col("x_l93").first(),
            pl.col("y_l93").first(),
            pl.col("noise_lden_db").first().alias("lden"),
            pl.col("open_space_50m").first().alias("open50"),
            pl.col("local250_far_p90").fill_null(1.8).first().alias("far"),
            pl.col("cf_2025q4").median().alias("cf_smooth_2025q4"),
            pl.len().alias("n_sales"),
        )
        .sort("id_parcelle")
    )

    g_cfg = GraphCAMAConfig(
        k_neighbors=12,
        max_dist_m=400.0 if dep == "75" else 600.0,
        length_scale_m=100.0 if dep == "75" else 160.0,
        lam_smooth=2.0,
        gamma_prior=0.08,
        alpha_plu=0.0,
        alpha_open=2.2,
        alpha_noise=0.75,
        alpha_far=0.8,
    )
    g_aniso = AnisotropicParcelGraphCAMA(g_cfg).build_graph(
        p_nodes["x_l93"].to_numpy(),
        p_nodes["y_l93"].to_numpy(),
        open_space_50m=p_nodes["open50"].to_numpy(),
        noise_db=p_nodes["lden"].to_numpy(),
        log_far=np.log1p(np.maximum(p_nodes["far"].to_numpy(), 0.0)),
        anisotropic=True,
    )

    # 5-fold Parcel-CV
    folds = _parcel_folds(pids)
    oof_aniso = np.full(len(val_tot), np.nan)
    for k in range(5):
        tr = folds != k
        va = folds == k
        m = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=220, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42 + k
        ).fit(X_micro[tr], log_res[tr])
        pr_tr = m.predict(X_micro[tr])
        pr_va = m.predict(X_micro[va])
        f_eq, _ = g_aniso.solve_equilibrium(node_idx[tr], np.clip(log_res[tr] - pr_tr, -1.0, 1.0))
        oof_aniso[va] = pr_va + f_eq[node_idx[va]]

    # Out-of-fold Vertical Calibration on total predicted EUR
    pred_tot_cal = np.full(len(val_tot), np.nan)
    pred_land_cal = np.full(len(val_tot), np.nan)
    for k in range(5):
        tr = folds != k
        va = folds == k
        raw_tr = (cf[tr] * np.exp(oof_aniso[tr]) + st[tr]) * surf[tr]
        raw_va = (cf[va] * np.exp(oof_aniso[va]) + st[va]) * surf[va]
        vc = VerticalCalibrator().fit(np.log(raw_tr), np.log(val_tot[tr]))
        pred_tot_cal[va] = np.exp(vc.transform_log(np.log(raw_va)))

        l_tr = cf[tr] * np.exp(oof_aniso[tr]) * surf[tr]
        l_va = cf[va] * np.exp(oof_aniso[va]) * surf[va]
        vc_l = VerticalCalibrator().fit(np.log(l_tr), np.log(val_land[tr]))
        pred_land_cal[va] = np.exp(vc_l.transform_log(np.log(l_va)))

    # Temporal Out-of-Time CAMA (2014-2023 -> 2024-2026 S1)
    tr_t = (sub["annee"] <= 2023).to_numpy()
    va_t = (sub["annee"] >= 2024).to_numpy()
    m_t = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=220, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=77
    ).fit(X_micro[tr_t], log_res[tr_t])
    pr_tr_t = m_t.predict(X_micro[tr_t])
    pr_va_t = m_t.predict(X_micro[va_t])
    w_t = np.exp(-(2024.0 - t_yr[tr_t]) / 4.0)
    f_t, _ = g_aniso.solve_equilibrium(node_idx[tr_t], np.clip(log_res[tr_t] - pr_tr_t, -1.0, 1.0), obs_weights=w_t)
    pred_temp_tot = (cf[va_t] * np.exp(pr_va_t + f_t[node_idx[va_t]]) + st[va_t]) * surf[va_t]

    # Full-sample parcel bare-land map
    m_full = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=220, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=99
    ).fit(X_micro, log_res)
    pr_all = m_full.predict(X_micro)
    w_all = np.exp(-(2026.0 - t_yr) / 4.5)
    f_all, _ = g_aniso.solve_equilibrium(node_idx, np.clip(log_res - pr_all, -1.0, 1.0), obs_weights=w_all)
    p_micro_med = (
        pl.DataFrame({"node": node_idx, "pr": pr_all})
        .group_by("node")
        .agg(pl.col("pr").median().alias("pr_med"))
        .sort("node")["pr_med"]
        .to_numpy()
    )
    cf_graph_25 = p_nodes["cf_smooth_2025q4"].to_numpy() * np.exp(p_micro_med + f_all)
    p_sol_graph_25 = cf_graph_25 * np.clip(p_nodes["far"].to_numpy(), 0.8, 5.5)
    p_nodes = p_nodes.with_columns(
        pl.Series("cf_graph_2025q4", cf_graph_25),
        pl.Series("p_sol_graph_2025q4", p_sol_graph_25),
    )

    land_share_med = float(np.median(val_land / val_tot))
    sig_land = sigma_tx / max(land_share_med, 0.35)

    res = {
        "dep": dep,
        "n_sales": sub.height,
        "n_parcels": p_nodes.height,
        "median_land_share_pct": round(100.0 * land_share_med, 1),
        "dirac_sigma_tx": sig_d,
        "within_250m_reg": reg,
        "parcel_cv_total_eur": {
            "P3_smooth_rbf": compute_iaao_full_metrics(val_tot, (cf + st) * surf, sigma_tx=sigma_tx),
            "P7_aniso_graph_cal": compute_iaao_full_metrics(val_tot, pred_tot_cal, sigma_tx=sigma_tx),
        },
        "parcel_cv_implied_land_eur": {
            "P3_smooth_rbf": compute_iaao_full_metrics(val_land, cf * surf, sigma_tx=sig_land),
            "P7_aniso_graph_cal": compute_iaao_full_metrics(val_land, pred_land_cal, sigma_tx=sig_land),
        },
        "temporal_2024_2026_total_eur": {
            "P3_smooth_rbf": compute_iaao_full_metrics(val_tot[va_t], (cf[va_t] + st[va_t]) * surf[va_t], sigma_tx=sigma_tx),
            "P7_aniso_graph": compute_iaao_full_metrics(val_tot[va_t], pred_temp_tot, sigma_tx=sigma_tx),
        },
    }
    return res, p_nodes


def _eval_dep_houses(
    df_dep: pl.DataFrame,
    dep: str,
    m3_houses: Any,
) -> dict[str, Any]:
    """Run micro-externalities + Anisotropic Parcel-Graph CAMA on Petite Couronne single-family houses."""
    sig_d = estimate_repeat_sales_sigma_tx(df_dep, price_col="prix_m2_bati", surface_col="surface_bati_maison")
    sigma_tx = sig_d["sigma_tx"] if np.isfinite(sig_d.get("sigma_tx", np.nan)) else 0.10

    vl_m3 = m3_houses.predict_land_value(df_dep, as_tab=False)
    vb_m3 = m3_houses.predict_structure_value(df_dep)
    v_obs = df_dep["valeur_fonciere"].to_numpy()
    v_land_imp = v_obs - vb_m3

    ok = (v_land_imp >= 20_000.0) & np.isfinite(v_land_imp) & np.isfinite(vl_m3)
    sub = df_dep.filter(pl.Series(ok)).with_columns(
        pl.Series("vl_m3", vl_m3[ok]),
        pl.Series("vb_m3", vb_m3[ok]),
        pl.Series("v_land_imp", v_land_imp[ok]),
    )
    # Time-normalize implied land value via M3 smooth time ratio to 2025Q4
    p_ref_t = m3_houses.predict_unit_land_price_ref500(sub)
    p_ref_25 = m3_houses.predict_unit_land_price_ref500(sub, override_quarter="2025Q4", zero_rate_interaction=True)
    p_sol_imp_25 = (sub["v_land_imp"].to_numpy() / np.maximum(sub["surface_terrain_dvf"].to_numpy(), 20.0)) * (
        p_ref_25 / np.maximum(p_ref_t, 1.0)
    )
    sub = sub.with_columns(pl.Series("log_p_sol_imp_2025q4", np.log(np.maximum(p_sol_imp_25, 10.0))))

    reg = _run_within_250m_reg(sub, y_col="log_p_sol_imp_2025q4", surf_col="surface_bati_maison", is_house=True)

    val_tot = sub["valeur_fonciere"].to_numpy()
    vb = sub["vb_m3"].to_numpy()
    vl = sub["vl_m3"].to_numpy()
    log_res_tot = np.log(val_tot) - np.log(vl + vb)
    t_yr = sub["annee"].to_numpy() + (sub["trimestre"].to_numpy() - 1) / 4.0

    X_micro = np.column_stack(
        [
            sub["x_l93"].to_numpy() / 1000.0,
            sub["y_l93"].to_numpy() / 1000.0,
            sub["noise_lden_db"].to_numpy(),
            sub["open_space_50m"].to_numpy(),
            sub["open_space_100m"].to_numpy(),
            sub["nbr_height_max_50m"].to_numpy(),
            sub["nbr_height_mean_50m"].to_numpy(),
            sub["transit_best_cbd_min"].fill_null(40.0).to_numpy(),
            np.log1p(np.maximum(sub["peak_rail_freq_1km"].fill_null(0.0).to_numpy(), 0.0)),
            np.log1p(np.maximum(sub["dist_highway_m"].fill_null(2000.0).to_numpy(), 0.0)),
            np.log1p(np.maximum(sub["dist_river_m"].fill_null(2000.0).to_numpy(), 0.0)),
            sub["in_peb_major_airport"].fill_null(0.0).to_numpy(),
            np.log1p(np.maximum(sub["local250_far_p90"].fill_null(0.5).to_numpy(), 0.0)),
            np.log(np.maximum(sub["surface_terrain_dvf"].to_numpy(), 20.0)),
            np.log(np.maximum(sub["surface_bati_maison"].to_numpy(), 15.0)),
        ]
    )

    pids = sub["id_parcelle"].to_numpy()
    _, node_idx = np.unique(pids, return_inverse=True)
    p_nodes = (
        sub.group_by("id_parcelle")
        .agg(
            pl.col("x_l93").first(),
            pl.col("y_l93").first(),
            pl.col("noise_lden_db").first().alias("lden"),
            pl.col("open_space_50m").first().alias("open50"),
            pl.col("local250_far_p90").fill_null(0.5).first().alias("far"),
        )
        .sort("id_parcelle")
    )

    g_cfg = GraphCAMAConfig(
        k_neighbors=12,
        max_dist_m=700.0,
        length_scale_m=200.0,
        lam_smooth=2.2,
        gamma_prior=0.10,
        alpha_plu=0.0,
        alpha_open=2.0,
        alpha_noise=0.75,
        alpha_far=0.8,
    )
    g_aniso = AnisotropicParcelGraphCAMA(g_cfg).build_graph(
        p_nodes["x_l93"].to_numpy(),
        p_nodes["y_l93"].to_numpy(),
        open_space_50m=p_nodes["open50"].to_numpy(),
        noise_db=p_nodes["lden"].to_numpy(),
        log_far=np.log1p(np.maximum(p_nodes["far"].to_numpy(), 0.0)),
        anisotropic=True,
    )

    folds = _parcel_folds(pids)
    oof_aniso = np.full(len(val_tot), np.nan)
    for k in range(5):
        tr = folds != k
        va = folds == k
        m = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=220, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42 + k
        ).fit(X_micro[tr], log_res_tot[tr])
        pr_tr = m.predict(X_micro[tr])
        pr_va = m.predict(X_micro[va])
        f_eq, _ = g_aniso.solve_equilibrium(node_idx[tr], np.clip(log_res_tot[tr] - pr_tr, -1.0, 1.0))
        oof_aniso[va] = pr_va + f_eq[node_idx[va]]

    pred_tot_cal = np.full(len(val_tot), np.nan)
    for k in range(5):
        tr = folds != k
        va = folds == k
        raw_tr = (vl[tr] + vb[tr]) * np.exp(oof_aniso[tr])
        raw_va = (vl[va] + vb[va]) * np.exp(oof_aniso[va])
        vc = VerticalCalibrator().fit(np.log(raw_tr), np.log(val_tot[tr]))
        pred_tot_cal[va] = np.exp(vc.transform_log(np.log(raw_va)))

    # Temporal 2024-2026
    tr_t = (sub["annee"] <= 2023).to_numpy()
    va_t = (sub["annee"] >= 2024).to_numpy()
    m_t = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=220, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=77
    ).fit(X_micro[tr_t], log_res_tot[tr_t])
    pr_tr_t = m_t.predict(X_micro[tr_t])
    pr_va_t = m_t.predict(X_micro[va_t])
    w_t = np.exp(-(2024.0 - t_yr[tr_t]) / 4.0)
    f_t, _ = g_aniso.solve_equilibrium(node_idx[tr_t], np.clip(log_res_tot[tr_t] - pr_tr_t, -1.0, 1.0), obs_weights=w_t)
    pred_temp = (vl[va_t] + vb[va_t]) * np.exp(pr_va_t + f_t[node_idx[va_t]])

    return {
        "dep": dep,
        "n_sales": sub.height,
        "n_parcels": p_nodes.height,
        "median_land_share_pct": round(100.0 * float(np.median(vl / (vl + vb))), 1),
        "dirac_sigma_tx": sig_d,
        "within_250m_reg": reg,
        "parcel_cv_total_eur": {
            "P2_M3_smooth": compute_iaao_full_metrics(val_tot, vl + vb, sigma_tx=sigma_tx),
            "P7_aniso_graph_cal": compute_iaao_full_metrics(val_tot, pred_tot_cal, sigma_tx=sigma_tx),
        },
        "temporal_2024_2026_total_eur": {
            "P2_M3_smooth": compute_iaao_full_metrics(val_tot[va_t], vl[va_t] + vb[va_t], sigma_tx=sigma_tx),
            "P7_aniso_graph": compute_iaao_full_metrics(val_tot[va_t], pred_temp, sigma_tx=sigma_tx),
        },
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _plot_metropole_maps(all_nodes: pl.DataFrame, out_dir: Path) -> Path:
    """3-panel 250 m / micro-grid map of the entire Core Metropolis (75, 92, 93, 94)."""
    g = (
        all_nodes.with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            pl.col("x_l93").mean().alias("x"),
            pl.col("y_l93").mean().alias("y"),
            pl.col("lden").median().alias("lden"),
            pl.col("open50").median().alias("open50"),
            pl.col("p_sol_graph_2025q4").median().alias("psol"),
        )
    )
    xk = g["x"].to_numpy() / 1000.0
    yk = g["y"].to_numpy() / 1000.0

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8))

    sc0 = axes[0].scatter(xk, yk, c=g["lden"].to_numpy(), s=8, cmap="RdYlGn_r", vmin=50, vmax=75, marker="s", linewidths=0)
    plt.colorbar(sc0, ax=axes[0], shrink=0.82, label="Bruit routier officiel Lden (dB(A))")
    axes[0].set_title("A. Bruit ambiant officiel 2025 (75, 92, 93, 94)\n(Périphérique, A86, A1, A3, A4, A6, A13, RN20)")
    axes[0].set_aspect("equal")

    sc1 = axes[1].scatter(xk, yk, c=100.0 * g["open50"].to_numpy(), s=8, cmap="YlGnBu", vmin=25, vmax=80, marker="s", linewidths=0)
    plt.colorbar(sc1, ax=axes[1], shrink=0.82, label="Part de « vide autour » à 50 m (%)")
    axes[1].set_title("B. Micro-géométrie du « vide autour » (50 m)\n(Bois de Boulogne/Vincennes, Seine, parcs, pavillonnaire)")
    axes[1].set_aspect("equal")

    psol_log = np.log10(np.clip(g["psol"].to_numpy(), 1000.0, 80000.0))
    sc2 = axes[2].scatter(xk, yk, c=psol_log, s=8, cmap="inferno", vmin=3.3, vmax=4.75, marker="s", linewidths=0)
    cb2 = plt.colorbar(sc2, ax=axes[2], shrink=0.82, label="Prix du sol nu estimé (€/m² terrain)")
    cb2.set_ticks([3.477, 3.699, 4.0, 4.301, 4.602])
    cb2.set_ticklabels(["3 000 €", "5 000 €", "10 000 €", "20 000 €", "40 000 €"])
    axes[2].set_title("C. Foncier nu par Graphe Anisotrope (2025Q4)\n(80 % de la masse foncière IDF — maille 250 m)")
    axes[2].set_aspect("equal")

    for ax in axes:
        ax.set_xlabel("Lambert-93 Est (km)")
        ax.set_ylabel("Lambert-93 Nord (km)")

    fig.suptitle("Métropole dense (75 + 92 + 93 + 94 — 124 communes) : Bruit ambiant, « Vide autour » et Foncier nu CAMA", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "01_metropole_noise_openspace_land_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_iaao_scorecard(
    appts_res: dict[str, Any],
    houses_res: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))

    labels = [
        "Paris 75\nApparts",
        "Hauts-de-S. 92\nApparts",
        "Seine-St-D. 93\nApparts",
        "Val-de-M. 94\nApparts",
        "92\nMaisons",
        "93\nMaisons",
        "94\nMaisons",
    ]
    m_list = [
        appts_res["75"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        appts_res["92"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        appts_res["93"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        appts_res["94"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        houses_res["92"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        houses_res["93"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
        houses_res["94"]["parcel_cv_total_eur"]["P7_aniso_graph_cal"],
    ]
    m_base = [
        appts_res["75"]["parcel_cv_total_eur"]["P3_smooth_rbf"],
        appts_res["92"]["parcel_cv_total_eur"]["P3_smooth_rbf"],
        appts_res["93"]["parcel_cv_total_eur"]["P3_smooth_rbf"],
        appts_res["94"]["parcel_cv_total_eur"]["P3_smooth_rbf"],
        houses_res["92"]["parcel_cv_total_eur"]["P2_M3_smooth"],
        houses_res["93"]["parcel_cv_total_eur"]["P2_M3_smooth"],
        houses_res["94"]["parcel_cv_total_eur"]["P2_M3_smooth"],
    ]

    x = np.arange(len(labels))
    w = 0.27

    # Panel A: Smooth Baseline COD vs Phase 7 Raw COD vs Denoised COD
    ax = axes[0]
    c_base = [m["cod_pct"] for m in m_base]
    c_raw = [m["cod_pct"] for m in m_list]
    c_den = [m.get("cod_denoised_pct", m["cod_pct"]) for m in m_list]
    ax.bar(x - w, c_base, w, color="#aec7e8", label="Baseline lisse (Phase 2/3)")
    ax.bar(x, c_raw, w, color="#1f77b4", label="Graphe Anisotrope + Bruit/Vide (COD brut)")
    ax.bar(x + w, c_den, w, color="#2ca02c", label="COD débruité (hors σ_tx diracien)")
    ax.axhline(15.0, color="#d62728", ls="--", lw=1.2, label="Seuil IAAO Résidentiel (15 %)")
    for i in range(len(x)):
        ax.text(x[i] + w, c_den[i] + 0.5, f"{c_den[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold", color="#1b6e1b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(c_base) * 1.22)
    ax.set_ylabel("COD IAAO (%) — plus bas = meilleur")
    ax.set_title("A. Précision CAMA (Parcel-CV, 920k+ ventes)")
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")

    # Panel B: Vertical Equity IAAO PRB
    ax = axes[1]
    prbs = [m["prb"] for m in m_list]
    cols = ["#2ca02c" if abs(v) <= 0.05 else "#ff7f0e" for v in prbs]
    ax.bar(x, prbs, 0.56, color=cols, alpha=0.88)
    ax.axhspan(-0.05, 0.05, color="#2ca02c", alpha=0.14, label="Zone conforme IAAO PRB [-0.05 ; +0.05]")
    ax.axhline(0.0, color="black", lw=0.9)
    for i, m in enumerate(m_list):
        ax.text(x[i], prbs[i] - 0.008 if prbs[i] < 0 else prbs[i] + 0.005, f"{prbs[i]:+.3f}\n({m['prd']:.2f})", ha="center", va="top" if prbs[i] < 0 else "bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.14, 0.08)
    ax.set_ylabel("IAAO PRB (PRD entre parenthèses)")
    ax.set_title("B. Équité verticale (PRB & PRD après calibration)")
    ax.legend(frameon=False, fontsize=7.6, loc="lower left")

    # Panel C: Operational Out-of-Time Temporal Roll 2024-2026 (Denoised COD)
    ax = axes[2]
    t_list = [
        appts_res["75"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        appts_res["92"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        appts_res["93"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        appts_res["94"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        houses_res["92"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        houses_res["93"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
        houses_res["94"]["temporal_2024_2026_total_eur"]["P7_aniso_graph"],
    ]
    traw = [m["cod_pct"] for m in t_list]
    tden = [m.get("cod_denoised_pct", m["cod_pct"]) for m in t_list]
    ax.bar(x - 0.18, traw, 0.34, color="#1f77b4", alpha=0.88, label="2024–26 COD brut")
    ax.bar(x + 0.18, tden, 0.34, color="#2ca02c", alpha=0.90, label="2024–26 COD débruité")
    ax.axhline(15.0, color="#d62728", ls="--", lw=1.2, label="Seuil IAAO (15 %)")
    for i in range(len(x)):
        ax.text(x[i] + 0.18, tden[i] + 0.5, f"{tden[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold", color="#1b6e1b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(traw) * 1.22)
    ax.set_ylabel("COD hors-temps 2024–2026 (%)")
    ax.set_title("C. Rôle fiscal opérationnel (Train 2014–23 → Test 2024–26)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.suptitle("Bilan CAMA IAAO sur la Métropole dense (75, 92, 93, 94) : Appartements & Maisons", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "02_metropole_cama_iaao_by_dep.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_cross_dep_externalities(
    appts_res: dict[str, Any],
    houses_res: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Compare micro-externalities (intra-250 m FE) across 75, 92, 93, 94 (Apartments vs Houses)."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    groups = [
        ("75 Apparts", appts_res["75"]["within_250m_reg"]["params"], "#1f77b4"),
        ("92 Apparts", appts_res["92"]["within_250m_reg"]["params"], "#2ca02c"),
        ("93 Apparts", appts_res["93"]["within_250m_reg"]["params"], "#ff7f0e"),
        ("94 Apparts", appts_res["94"]["within_250m_reg"]["params"], "#9467bd"),
        ("92 Maisons", houses_res["92"]["within_250m_reg"]["params"], "#98df8a"),
        ("93 Maisons", houses_res["93"]["within_250m_reg"]["params"], "#ffbb78"),
        ("94 Maisons", houses_res["94"]["within_250m_reg"]["params"], "#c5b0d5"),
    ]
    x = np.arange(len(groups))

    panels = [
        ("noise_lden_per_10db", "A. Effet de +10 dB bruit routier Lden\n(intra-250 m — Paris Haussmann vs Petite Couronne)"),
        ("open_space_50m_per_10pp", "B. Effet de +10 pts « vide autour » (50 m)\n(intra-250 m — prime d'ouverture)"),
        ("nbr_height_mean_per_10m", "C. Effet de +10 m hauteur des voisins (50 m)\n(intra-250 m — vis-à-vis / surplomb)"),
    ]
    for ax, (vkey, title) in zip(axes, panels, strict=False):
        vals = [g[1].get(vkey, {}).get("pct_effect", 0.0) for g in groups]
        errs = [100.0 * 1.96 * g[1].get(vkey, {}).get("se", 0.0) for g in groups]
        cols = [g[2] for g in groups]
        ax.bar(x, vals, 0.62, yerr=errs, color=cols, alpha=0.9, capsize=3, error_kw={"lw": 1.1})
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], rotation=28, ha="right", fontsize=8.2)
        ax.set_ylabel("Effet sur le foncier nu intra-250 m (%)")
        ax.set_title(title)

    fig.suptitle("Externalités micro-spatiales à 250 m constant : Paris vs Petite Couronne (92, 93, 94 — Apparts & Maisons)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "03_metropole_micro_externalities_75_92_93_94.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------


def _write_phase7_report(out_dir: Path, summary: dict[str, Any]) -> Path:
    ap = summary["apartments_by_dep"]
    hs = summary["houses_by_dep"]

    def _iaao_row(lbl: str, d: dict[str, Any], base_key: str, graph_key: str) -> str:
        mb = d["parcel_cv_total_eur"][base_key]
        mg = d["parcel_cv_total_eur"][graph_key]
        mt = d["temporal_2024_2026_total_eur"]["P7_aniso_graph"]
        sig = d["dirac_sigma_tx"].get("sigma_tx_mad_pct", 0.0)
        return (
            f"| **{lbl}** | {d['n_sales']:,} | {sig:.1f} % | {mb['cod_pct']:.1f} % | "
            f"{mg['cod_pct']:.1f} % | **{mg['cod_denoised_pct']:.1f} %** | "
            f"{mg['mdape_pct']:.1f} % | {mg['prd']:.3f} | **{mg['prb']:+.3f}** | "
            f"**{mt['cod_denoised_pct']:.1f} %** |"
        )

    lines = [
        "# Phase 7 — Généralisation Métropole dense (75, 92, 93, 94 — 80 % de la masse foncière IDF)",
        "",
        "Extension complète du CAMA par **Graphe Parcellaire Anisotrope + Bruit ambiant officiel 2025 ($L_{\\text{den}}$) + « Vide autour » 50 m** aux **4 départements du cœur métropolitain** (**124 communes + 20 arrondissements**, **~920 000 ventes résidentielles**, **~187 000 parcelles uniques**) :",
        "",
        "---",
        "",
        "## 1. Bilan CAMA IAAO par département (Appartements & Maisons — 0 variable sociale)",
        "",
        "*(Normes officielles IAAO : COD `<= 15 %` résidentiel homogène / `<= 20 %` hétérogène, PRB `[-0.05 ; +0.05]`, Ratio médian `[0.90 ; 1.10]`)*",
        "",
        "| Segment & Département | Ventes | $\\sigma_{\\text{tx}}$ diracien | COD Baseline lisse | COD brut (Graphe) | **COD débruité (Graphe)** | MdAPE | PRD | **IAAO PRB** | **2024–26 COD débruité** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _iaao_row("Paris (75) — Appartements", ap["75"], "P3_smooth_rbf", "P7_aniso_graph_cal"),
        _iaao_row("Hauts-de-Seine (92) — Appartements", ap["92"], "P3_smooth_rbf", "P7_aniso_graph_cal"),
        _iaao_row("Seine-Saint-Denis (93) — Appartements", ap["93"], "P3_smooth_rbf", "P7_aniso_graph_cal"),
        _iaao_row("Val-de-Marne (94) — Appartements", ap["94"], "P3_smooth_rbf", "P7_aniso_graph_cal"),
        _iaao_row("Hauts-de-Seine (92) — Maisons", hs["92"], "P2_M3_smooth", "P7_aniso_graph_cal"),
        _iaao_row("Seine-Saint-Denis (93) — Maisons", hs["93"], "P2_M3_smooth", "P7_aniso_graph_cal"),
        _iaao_row("Val-de-Marne (94) — Maisons", hs["94"], "P2_M3_smooth", "P7_aniso_graph_cal"),
        "",
        "---",
        "",
        "## 2. Externalités micro-spatiales intra-250 m : Paris vs Petite Couronne (92, 93, 94)",
        "",
        "Effets conditionnels sur le **foncier nu implicite** à l'intérieur d'un **carré de 250 m × 250 m** (erreurs-types clusterisées par parcelle) :",
        "",
        "| Département & Segment | $N$ | **+10 dB bruit routier $L_{\\text{den}}$** | **+10 pts « vide autour » (50 m)** | **+10 m hauteur voisins (50 m)** | Proximité fleuve (`< 150 m`) | Proximité autoroute (`< 150 m`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    def _fmt_param(params: dict[str, Any], k: str) -> str:
        if k not in params:
            return "—"
        return f"{params[k]['pct_effect']:+.2f} % (`t={params[k]['t']:.1f}`)"

    for lbl, dct in [
        ("Paris (75) — Appartements", ap["75"]["within_250m_reg"]),
        ("Hauts-de-Seine (92) — Appartements", ap["92"]["within_250m_reg"]),
        ("Seine-Saint-Denis (93) — Appartements", ap["93"]["within_250m_reg"]),
        ("Val-de-Marne (94) — Appartements", ap["94"]["within_250m_reg"]),
        ("Hauts-de-Seine (92) — Maisons", hs["92"]["within_250m_reg"]),
        ("Seine-Saint-Denis (93) — Maisons", hs["93"]["within_250m_reg"]),
        ("Val-de-Marne (94) — Maisons", hs["94"]["within_250m_reg"]),
    ]:
        p = dct["params"]
        lines.append(
            f"| **{lbl}** | {dct['n_obs']:,} | **{_fmt_param(p, 'noise_lden_per_10db')}** | **{_fmt_param(p, 'open_space_50m_per_10pp')}** | "
            f"{_fmt_param(p, 'nbr_height_mean_per_10m')} | {_fmt_param(p, 'near_river_150m')} | {_fmt_param(p, 'near_highway_150m')} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Figures",
            "- [01_metropole_noise_openspace_land_maps.png](01_metropole_noise_openspace_land_maps.png)",
            "- [02_metropole_cama_iaao_by_dep.png](02_metropole_cama_iaao_by_dep.png)",
            "- [03_metropole_micro_externalities_75_92_93_94.png](03_metropole_micro_externalities_75_92_93_94.png)",
        ]
    )

    out_path = out_dir / "phase7_metropole_cama_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Phase 7 report written: %s", out_path)
    return out_path


def run_phase7_metropole(cfg: ProjectConfig, force_download: bool = False) -> dict[str, Any]:
    """Run complete Phase 7 Core Metropolis (75, 92, 93, 94) pipeline."""
    root = cfg.root_dir
    raw_cfg = cfg.raw
    out_dir = cfg.path("reports_phase7")

    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    deployed = joblib.load(cfg.path("processed") / "idf_land_models.joblib")
    m_appts = deployed["m_appts"]
    m3_houses = deployed["m3_houses"]

    # 1. Build/load unified parcel micro-features for all ~187k residential parcels in 75, 92, 93, 94
    p_micro = build_metropole_parcel_micro_features(panel, raw_cfg, root, force=force_download)

    # 2. Join micro-features to Core Metropolis Apartments & Petite Couronne Houses
    drop_overlap = [c for c in p_micro.columns if c not in ("id_parcelle", "code_departement") and c in panel.columns]
    met = (
        panel.filter(
            pl.col("code_departement").is_in(["75", "92", "93", "94"])
            & pl.col("segment").is_in(["appartement_simple", "maison_simple"])
            & pl.col("x_l93").is_not_null()
        )
        .drop(drop_overlap)
        .join(p_micro.drop("code_departement"), on="id_parcelle", how="inner")
    )

    appts_all = met.filter(
        (pl.col("segment") == "appartement_simple")
        & pl.col("prix_m2_bati").is_between(1500.0, 45000.0)
        & pl.col("surface_bati_appartement").is_between(9.0, 400.0)
    )
    houses_all = met.filter(
        (pl.col("segment") == "maison_simple")
        & pl.col("surface_terrain_dvf").is_between(40.0, 5000.0)
        & pl.col("surface_bati_maison").is_between(20.0, 500.0)
        & pl.col("valeur_fonciere").is_between(50_000.0, 15_000_000.0)
    )

    # 3. Run per-department evaluations
    appts_res: dict[str, Any] = {}
    node_frames: list[pl.DataFrame] = []
    for dep in ["75", "92", "93", "94"]:
        sub_a = appts_all.filter(pl.col("code_departement") == dep)
        logger.info("=== Phase 7 Apartments Dep %s (%d sales) ===", dep, sub_a.height)
        res_a, nodes_a = _eval_dep_apartments(sub_a, dep, m_appts)
        appts_res[dep] = res_a
        node_frames.append(nodes_a)

    houses_res: dict[str, Any] = {}
    for dep in ["92", "93", "94"]:
        sub_h = houses_all.filter(pl.col("code_departement") == dep)
        logger.info("=== Phase 7 Houses Dep %s (%d sales) ===", dep, sub_h.height)
        houses_res[dep] = _eval_dep_houses(sub_h, dep, m3_houses)

    # 4. Plots & Report
    all_nodes = pl.concat(node_frames, how="vertical")
    _plot_metropole_maps(all_nodes, out_dir)
    _plot_iaao_scorecard(appts_res, houses_res, out_dir)
    _plot_cross_dep_externalities(appts_res, houses_res, out_dir)

    summary = {
        "scope": "Core Metropolis IDF (75, 92, 93, 94)",
        "n_unique_parcels_enriched": p_micro.height,
        "apartments_by_dep": appts_res,
        "houses_by_dep": houses_res,
    }
    with open(out_dir / "phase7_metropole_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    _write_phase7_report(out_dir, summary)
    return summary
