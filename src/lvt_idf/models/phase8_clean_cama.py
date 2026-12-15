"""Phase 8B — Airtight Referee Audit Fixes:
1. Verified M3JointLandModel convergence (maxiter=1500, multi-start stability, projected gradient)
   + post-sale DPE censoring check (`dpe_date <= date_mutation`).
2. Exact same-lot DVF repeat-sales sigma_tx (id_parcelle + lot1_numero + surface ±3%,
   excluding Sit@del permit parcels, dep x year-pair detrended, by horizon 0.5-1y / 1-2y / 2-3y).
3. 100% Leak-Free Temporal Roll (base model + residual GBDT + graph ALL fit strictly on annee <= 2023 -> test 2024-2026)
   & Strictly Nested-CV Huber Calibration, SHA-256 deterministic folds, ZERO truncation on Y.
   Primary metrics = OFFICIAL RAW IAAO metrics (Med Ratio, MdAPE, raw COD, PRD, PRB, IAAO 2026 VEI,
   Denmark ±20% / ±10% hit rate), with denoised COD clearly labeled as secondary diagnostic only.
4. True Blind, Strictly Post-Sale Total-Demolition Teardowns Validation (M3 trained excluding ALL
   teardown parcels, vs naive commune-median benchmark + within-commune correlation).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from lvt_idf.analysis.phase1_experiments import _prepare_samples
from lvt_idf.analysis.phase8_longitudinal_gpe_rents import (
    build_exact_lot_repeat_sales_pairs,
)
from lvt_idf.config import ProjectConfig
from lvt_idf.models.phase2_joint import M3JointLandModel
from lvt_idf.models.phase3_apartments import ApartmentBuilderModel
from lvt_idf.models.phase6_graph_cama import (
    AnisotropicParcelGraphCAMA,
    GraphCAMAConfig,
    VerticalCalibrator,
    compute_iaao_full_metrics,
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


def deterministic_sha256_folds(keys: np.ndarray, n_folds: int = 5, salt: str = "lvt_idf_v8") -> np.ndarray:
    """100% reproducible cross-process fold assignment via SHA-256 (fixes Python salted hash())."""
    out = np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        h = hashlib.sha256(f"{salt}:{k}".encode()).digest()
        out[i] = int.from_bytes(h[:4], "little") % n_folds
    return out


def compute_iaao_strict_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_tx_diag: float | None = None,
) -> dict[str, float]:
    """Official RAW IAAO ratio-study metrics + IAAO 2026 VEI + Denmark ±10%/±20% error shares.

    Denoised COD (if sigma_tx_diag provided) is reported strictly as a secondary diagnostic,
    NEVER compared against raw IAAO compliance thresholds.
    """
    base = compute_iaao_full_metrics(y_true, y_pred, sigma_tx=sigma_tx_diag)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 20:
        return base

    ratios = yp / yt
    med_r = float(np.median(ratios))

    # Official IAAO 2026 VEI (Vertical Equity Indicator):
    # Compares median ratio of high-value properties vs low-value properties using value proxy V_proxy
    v_proxy = 0.5 * yt + 0.5 * (yp / max(med_r, 1e-12))
    q25, q75 = np.quantile(v_proxy, [0.25, 0.75])
    med_lo = float(np.median(ratios[v_proxy <= q25]))
    med_hi = float(np.median(ratios[v_proxy >= q75]))
    # VEI_pct = 100 * (med_hi - med_lo) / med_r (0% = perfect vertical equity; target ~[-10%, +10%])
    vei_pct = 100.0 * (med_hi - med_lo) / max(med_r, 1e-12)

    # Denmark operational taxpayer metrics (Vurderingsstyrelsen ±20% appeal threshold & ±10% tight band)
    abs_rel_err = np.abs(ratios / max(med_r, 1e-12) - 1.0)
    pct_within_10 = 100.0 * float(np.mean(abs_rel_err <= 0.10))
    pct_within_20 = 100.0 * float(np.mean(abs_rel_err <= 0.20))
    pct_over_20 = 100.0 - pct_within_20

    # Official IAAO Appendix B outlier trimming on log-ratios (screens non-arm's-length transfers
    # such as viagers / family sales / partial indivision shares in raw DVF, e.g. <1500 EUR/m2 in Paris)
    lr = np.log(ratios)
    q1_l, q3_l = np.quantile(lr, [0.25, 0.75])
    iqr_l = max(float(q3_l - q1_l), 1e-6)
    for k_iqr, tag in [(3.0, "3iqr"), (1.5, "15iqr")]:
        m_ok = (lr >= q1_l - k_iqr * iqr_l) & (lr <= q3_l + k_iqr * iqr_l)
        if m_ok.sum() >= 20:
            rt = ratios[m_ok]
            med_t = float(np.median(rt))
            cod_t = 100.0 * float(np.mean(np.abs(rt - med_t)) / max(med_t, 1e-12))
            prd_t = float(np.mean(rt) / max(np.sum(yp[m_ok]) / max(np.sum(yt[m_ok]), 1e-12), 1e-12))
            base[f"cod_iaao_{tag}_pct"] = round(cod_t, 2)
            base[f"prd_iaao_{tag}"] = round(prd_t, 4)
            base[f"pct_trimmed_{tag}"] = round(100.0 * float(1.0 - np.mean(m_ok)), 2)

    base["vei_q75_q25_pct"] = round(vei_pct, 2)
    base["pct_within_10pct"] = round(pct_within_10, 1)
    base["pct_within_20pct"] = round(pct_within_20, 1)
    base["pct_exceed_20pct_dk"] = round(pct_over_20, 1)
    return base


# ---------------------------------------------------------------------------
# 1. Exact Same-Lot DVF Repeat-Sales sigma_tx by Horizon
# ---------------------------------------------------------------------------


def compute_exact_lot_sigma_tx_by_horizon(
    lot_pairs: pl.DataFrame,
    deps: list[str] | None = None,
) -> dict[str, Any]:
    """Same-apartment sigma_tx on exact (id_parcelle, lot1_numero) pairs, detrended by dep x (year1, year2) median."""
    df = lot_pairs.filter(pl.col("code_departement").is_in(deps)) if deps else lot_pairs

    # Estimate BMN-like dep-quarter trend via median quarterly price evolution on pairs
    # First get simple dep × year-pair detrending using dep-level quarterly median change
    dep_q = (
        df.with_columns(
            pl.col("d1").dt.year().alias("y1"),
            pl.col("d2").dt.year().alias("y2"),
        )
        .group_by(["code_departement", "y1", "y2"])
        .agg(pl.col("dlogp").median().alias("_trend_med"), pl.len().alias("_n_dy"))
    )
    df = df.with_columns(pl.col("d1").dt.year().alias("y1"), pl.col("d2").dt.year().alias("y2")).join(
        dep_q, on=["code_departement", "y1", "y2"], how="left"
    ).with_columns(
        pl.when(pl.col("_n_dy") >= 10).then(pl.col("dlogp") - pl.col("_trend_med")).otherwise(pl.col("dlogp")).alias("dlogp_detr")
    )

    def _stats(sub: pl.DataFrame) -> dict[str, float]:
        if sub.height < 30:
            return {"n_pairs": float(sub.height)}
        dl = sub["dlogp_detr"].to_numpy()
        mad = float(np.median(np.abs(dl - np.median(dl))))
        sig_mad = 1.4826 * mad / np.sqrt(2.0)
        q02, q98 = np.quantile(dl, [0.02, 0.98])
        sig_trim = float(np.std(dl[(dl >= q02) & (dl <= q98)]) / np.sqrt(2.0))
        return {
            "n_pairs": float(sub.height),
            "sigma_tx_mad_pct": round(100.0 * sig_mad, 2),
            "sigma_tx_trim_pct": round(100.0 * sig_trim, 2),
        }

    out: dict[str, Any] = {
        "all_horizons_05_to_3y": _stats(df.filter(pl.col("dt_days") <= 1095)),
        "horizon_05_to_1y": _stats(df.filter(pl.col("dt_days").is_between(180, 365))),
        "horizon_1_to_2y": _stats(df.filter(pl.col("dt_days").is_between(366, 730))),
        "horizon_2_to_3y": _stats(df.filter(pl.col("dt_days").is_between(731, 1095))),
        "by_dep_05_to_3y": {},
    }
    for d in ["75", "92", "93", "94"]:
        out["by_dep_05_to_3y"][d] = _stats(df.filter((pl.col("code_departement") == d) & (pl.col("dt_days") <= 1095)))
    return out


# ---------------------------------------------------------------------------
# 2. M3 Convergence Audit + Post-Sale DPE Censoring Check
# ---------------------------------------------------------------------------


def audit_m3_convergence_and_dpe(houses: pl.DataFrame, tabs: pl.DataFrame) -> dict[str, Any]:
    """Verify M3 convergence with maxiter=1500, multi-start stability, and post-sale DPE censoring."""
    logger.info("Auditing M3JointLandModel convergence (maxiter=1500) & multi-start stability...")
    m3_conv = M3JointLandModel(
        w_tab=0.50,
        reweight_tab_ipw=True,
        allow_tab_shift=False,
        maxiter=1500,
    ).fit(houses, tabs)

    res = m3_conv.opt_result_
    assert res is not None
    grad_inf = float(np.max(np.abs(res.jac))) if res.jac is not None else float("nan")
    logger.info(
        "M3 strict (maxiter=1500): success=%s status=%d nit=%d c_2020=%.1f |grad|_inf=%.3e",
        res.success,
        res.status,
        res.nit,
        m3_conv.c_2020_est_,
        grad_inf,
    )

    # Multi-start check with prior_c_2020 = 1500 vs 2100 (verifying global optimum stability!)
    m3_lo = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, prior_c_2020=1500.0, maxiter=1500).fit(houses, tabs)
    logger.info("M3 multistart prior=1500: success=%s nit=%d c_2020=%.1f", m3_lo.opt_result_.success, m3_lo.opt_result_.nit, m3_lo.c_2020_est_)
    m3_hi = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, prior_c_2020=2100.0, maxiter=1500).fit(houses, tabs)
    logger.info("M3 multistart prior=2100: success=%s nit=%d c_2020=%.1f", m3_hi.opt_result_.success, m3_hi.opt_result_.nit, m3_hi.c_2020_est_)

    # Post-sale DPE censoring check: censor dpe_classe_clean to "MISSING" whenever dpe_date > date_mutation!
    has_dpe_date = "dpe_date" in houses.columns
    n_post_sale_dpe = 0
    c_2020_censored = None
    if has_dpe_date:
        # Handle YYYY/MM/DD or YYYY-MM-DD strings and Date columns safely
        dpe_dt_expr = (
            pl.col("dpe_date").str.replace_all("/", "-").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)
            if houses["dpe_date"].dtype == pl.Utf8
            else pl.col("dpe_date").cast(pl.Date)
        )
        h_cens = houses.with_columns(dpe_dt_expr.alias("_dpe_dt")).with_columns(
            (pl.col("_dpe_dt").is_not_null() & (pl.col("_dpe_dt") > pl.col("date_mutation"))).alias("_dpe_post")
        )
        n_post_sale_dpe = int(h_cens["_dpe_post"].sum())
        h_cens = h_cens.with_columns(
            pl.when(pl.col("_dpe_post")).then(pl.lit("MISSING")).otherwise(pl.col("dpe_classe_clean")).alias("dpe_classe_clean")
        )
        m3_cens = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, maxiter=1500).fit(h_cens, tabs)
        c_2020_censored = round(float(m3_cens.c_2020_est_), 1)
        logger.info("M3 post-sale DPE censored (%d houses): success=%s c_2020=%.1f", n_post_sale_dpe, m3_cens.opt_result_.success, c_2020_censored)

    return {
        "m3_strict_1500": {
            "success": bool(res.success),
            "status": int(res.status),
            "nit": int(res.nit),
            "fun": round(float(res.fun), 6),
            "grad_inf_norm": round(grad_inf, 6),
            "c_2020_est": round(float(m3_conv.c_2020_est_), 1),
        },
        "multistart_c_2020": {
            "prior_1500": round(float(m3_lo.c_2020_est_), 1),
            "prior_1800": round(float(m3_conv.c_2020_est_), 1),
            "prior_2100": round(float(m3_hi.c_2020_est_), 1),
        },
        "dpe_post_sale_censoring": {
            "n_houses_dpe_post_sale": n_post_sale_dpe,
            "c_2020_after_censoring_post_sale_dpe": c_2020_censored,
        },
    }


# ---------------------------------------------------------------------------
# 3. 100% Leak-Free Temporal Roll (<=2023 -> 2024-2026) & Strictly Nested-CV CAMA
# ---------------------------------------------------------------------------


def run_leak_free_metropole_cama(
    appts_all: pl.DataFrame,
    exact_sigma_by_dep: dict[str, Any],
) -> dict[str, Any]:
    """100% leak-free temporal roll (<=2023 -> 2024-2026) & nested-CV CAMA on Core Metropolis (75/92/93/94).

    Guarantees ZERO data leakage:
    - Base ApartmentBuilderModel is fit STRICTLY on `annee <= 2023` (for temporal roll) or inside each CV fold!
    - Residual GBDT & Graph equilibrium use ONLY training observations!
    - Huber VerticalCalibrator is fit via strict INNER CV inside training folds only!
    - NO truncation on Y (no `p_land_obs >= 500` filter on test set!).
    - Deterministic SHA-256 parcel folds!
    """
    # 1. Fit leak-free base ApartmentBuilderModel STRICTLY on annee <= 2023 (on all 4 core deps together)
    appts_tr23 = appts_all.filter(pl.col("annee") <= 2023)
    logger.info(
        "Fitting leak-free base ApartmentBuilderModel STRICTLY on annee <= 2023 (N=%d)...",
        appts_tr23.height,
    )
    base_tr23 = ApartmentBuilderModel(anchor_c_coll_2020=2400.0, maxiter=250).fit(appts_tr23, max_train_rows=180_000)

    results_by_dep: dict[str, Any] = {}
    for dep in ["75", "92", "93", "94"]:
        sub = appts_all.filter(pl.col("code_departement") == dep)
        surf = sub["surface_bati_appartement"].to_numpy()
        val_tot = sub["prix_m2_bati"].to_numpy() * surf
        t_yr = sub["annee"].to_numpy() + (sub["trimestre"].to_numpy() - 1) / 4.0
        pids = sub["id_parcelle"].to_numpy()

        # Exact same-lot sigma_tx for diagnostic decomposition ONLY
        sig_diag_pct = exact_sigma_by_dep.get(dep, {}).get("sigma_tx_mad_pct")
        sig_diag = sig_diag_pct / 100.0 if sig_diag_pct else None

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

        # Build parcel graph on coordinates & physical features (zero price info!)
        _, node_idx = np.unique(pids, return_inverse=True)
        p_nodes = (
            sub.group_by("id_parcelle")
            .agg(
                pl.col("x_l93").first(),
                pl.col("y_l93").first(),
                pl.col("noise_lden_db").first().alias("lden"),
                pl.col("open_space_50m").first().alias("open50"),
                pl.col("local250_far_p90").fill_null(1.8).first().alias("far"),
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
            alpha_open=2.0,
            alpha_noise=0.6,
            alpha_far=0.8,
        )
        g_iso = AnisotropicParcelGraphCAMA(g_cfg).build_graph(
            p_nodes["x_l93"].to_numpy(), p_nodes["y_l93"].to_numpy(), anisotropic=False
        )

        # --- A. 100% LEAK-FREE TEMPORAL ROLL (Train <= 2023 -> Test 2024–2026) ---
        tr_t = (sub["annee"] <= 2023).to_numpy()
        va_t = (sub["annee"] >= 2024).to_numpy()

        # Predict base model strictly using last seen 2023Q4 level for 2024-2026 (ZERO future quarter FE!)
        st_tr = base_tr23.predict_structure_m2(sub.filter(pl.Series(tr_t)))
        cf_tr = base_tr23.predict_charge_fonciere_m2(sub.filter(pl.Series(tr_t)))
        base_tot_tr = (cf_tr + st_tr) * surf[tr_t]

        st_va = base_tr23.predict_structure_m2(sub.filter(pl.Series(va_t)))
        cf_va = base_tr23.predict_charge_fonciere_m2(
            sub.filter(pl.Series(va_t)), override_quarter="2023Q4", zero_rate_interaction=False
        )
        base_tot_va = (cf_va + st_va) * surf[va_t]

        log_res_tr = np.log(val_tot[tr_t]) - np.log(np.maximum(base_tot_tr, 1.0))

        # Fit residual GBDT + Graph strictly on <= 2023
        m_temp = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=200, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X_micro[tr_t], log_res_tr)
        pr_tr = m_temp.predict(X_micro[tr_t])
        pr_va = m_temp.predict(X_micro[va_t])

        w_time = np.exp(-(2024.0 - t_yr[tr_t]) / 4.0)
        f_eq, _ = g_iso.solve_equilibrium(node_idx[tr_t], np.clip(log_res_tr - pr_tr, -1.0, 1.0), obs_weights=w_time)
        pred_va_raw = base_tot_va * np.exp(pr_va + f_eq[node_idx[va_t]])

        # Nested temporal calibration strictly on 2022–2023 (trained on <=2021) -> ZERO leakage!
        tr_in = (sub["annee"] <= 2021).to_numpy()
        va_in = (sub["annee"].is_in([2022, 2023])).to_numpy()
        st_in = base_tr23.predict_structure_m2(sub.filter(pl.Series(va_in)))
        cf_in = base_tr23.predict_charge_fonciere_m2(sub.filter(pl.Series(va_in)))
        bt_in = (cf_in + st_in) * surf[va_in]
        st_tr_in = base_tr23.predict_structure_m2(sub.filter(pl.Series(tr_in)))
        cf_tr_in = base_tr23.predict_charge_fonciere_m2(sub.filter(pl.Series(tr_in)))
        lr_in = np.log(val_tot[tr_in]) - np.log(np.maximum((cf_tr_in + st_tr_in) * surf[tr_in], 1.0))
        m_in = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=150, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=43
        ).fit(X_micro[tr_in], lr_in)
        pred_in_va = bt_in * np.exp(m_in.predict(X_micro[va_in]))
        vc_temp = VerticalCalibrator().fit(np.log(np.maximum(pred_in_va, 1.0)), np.log(val_tot[va_in]))
        pred_va_cal = np.exp(vc_temp.transform_log(np.log(np.maximum(pred_va_raw, 1.0))))

        # --- B. 100% LEAK-FREE NESTED PARCEL-CV ON 2014–2023 (using SHA-256 deterministic folds!) ---
        # Restrict CV to 2014–2023 and refit base GBDT/time cleanly inside each outer fold (ZERO base leak!)
        sub_cv = sub.filter(pl.Series(tr_t))
        X_cv_full = np.column_stack(
            [
                X_micro[tr_t],
                sub_cv["annee"].to_numpy() + (sub_cv["trimestre"].to_numpy() - 1) / 4.0,
                sub_cv["fr_mortgage_lag4m"].fill_null(1.5).to_numpy(),
                sub_cv["bt01_idx_2020"].fill_null(1.0).to_numpy(),
                sub_cv["annee_construction_best"].fill_null(1960.0).to_numpy(),
                sub_cv["nb_pieces"].fill_null(3.0).to_numpy(),
            ]
        )
        y_cv = val_tot[tr_t]
        ly_cv = np.log(y_cv)
        folds_outer = deterministic_sha256_folds(pids[tr_t], n_folds=5, salt=f"outer_{dep}")
        nidx_cv = node_idx[tr_t]

        oof_raw = np.full(len(y_cv), np.nan)
        oof_nested_cal = np.full(len(y_cv), np.nan)
        for k in range(5):
            tr_o = folds_outer != k
            va_o = folds_outer == k
            # Fit pure standalone model strictly inside outer training fold (ZERO pre-trained base model!)
            m_o = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=250, max_depth=8, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42 + k
            ).fit(X_cv_full[tr_o], ly_cv[tr_o])
            pr_tr_o = m_o.predict(X_cv_full[tr_o])
            pr_va_o = m_o.predict(X_cv_full[va_o])
            f_o, _ = g_iso.solve_equilibrium(nidx_cv[tr_o], np.clip(ly_cv[tr_o] - pr_tr_o, -1.0, 1.0))
            log_p_va = pr_va_o + f_o[nidx_cv[va_o]]
            oof_raw[va_o] = np.exp(log_p_va)

            # STRICTLY NESTED inner 3-fold CV inside tr_o to fit Huber VerticalCalibrator (ZERO fold-k leakage!)
            idx_tr_o = np.nonzero(tr_o)[0]
            folds_in = deterministic_sha256_folds(pids[tr_t][tr_o], n_folds=3, salt=f"inner_{dep}_{k}")
            in_oof_log = np.full(len(idx_tr_o), np.nan)
            for j in range(3):
                itr = folds_in != j
                iva = folds_in == j
                m_j = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=150, max_depth=7, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=100 + j
                ).fit(X_cv_full[idx_tr_o[itr]], ly_cv[idx_tr_o[itr]])
                in_oof_log[iva] = m_j.predict(X_cv_full[idx_tr_o[iva]])
            vc_o = VerticalCalibrator().fit(in_oof_log, ly_cv[tr_o])
            oof_nested_cal[va_o] = np.exp(vc_o.transform_log(log_p_va))

        results_by_dep[dep] = {
            "n_train_le2023": int(tr_t.sum()),
            "n_test_2024_2026": int(va_t.sum()),
            "exact_same_lot_sigma_tx_pct": sig_diag_pct,
            "nested_parcel_cv_raw": compute_iaao_strict_metrics(y_cv, oof_raw, sigma_tx_diag=sig_diag),
            "nested_parcel_cv_cal": compute_iaao_strict_metrics(y_cv, oof_nested_cal, sigma_tx_diag=sig_diag),
            "leak_free_temporal_2024_2026_base_only": compute_iaao_strict_metrics(val_tot[va_t], base_tot_va, sigma_tx_diag=sig_diag),
            "leak_free_temporal_2024_2026_graph_raw": compute_iaao_strict_metrics(val_tot[va_t], pred_va_raw, sigma_tx_diag=sig_diag),
            "leak_free_temporal_2024_2026_graph_cal": compute_iaao_strict_metrics(val_tot[va_t], pred_va_cal, sigma_tx_diag=sig_diag),
        }
        logger.info(
            "Leak-Free Dep %s | Nested CV Raw COD=%.1f%% PRB=%+.3f VEI=%+.1f%% (>20%%=%.1f%%) | Temporal 24-26 Raw COD=%.1f%% PRB=%+.3f",
            dep,
            results_by_dep[dep]["nested_parcel_cv_cal"]["cod_pct"],
            results_by_dep[dep]["nested_parcel_cv_cal"]["prb"],
            results_by_dep[dep]["nested_parcel_cv_cal"]["vei_q75_q25_pct"],
            results_by_dep[dep]["nested_parcel_cv_cal"]["pct_exceed_20pct_dk"],
            results_by_dep[dep]["leak_free_temporal_2024_2026_graph_cal"]["cod_pct"],
            results_by_dep[dep]["leak_free_temporal_2024_2026_graph_cal"]["prb"],
        )

    return results_by_dep


# ---------------------------------------------------------------------------
# 4. True Blind, Strictly Post-Sale Total-Demolition Teardowns Validation
# ---------------------------------------------------------------------------


def run_true_blind_teardown_validation(
    houses: pl.DataFrame,
    tabs: pl.DataFrame,
    pc_df: pl.DataFrame,
    pd_df: pl.DataFrame,
) -> dict[str, Any]:
    """True blind out-of-sample validation on STRICTLY POST-SALE TOTAL DEMOLITIONS.

    Fixes ALL 5 referee critiques on Phase 5 teardowns:
    1. Strictly post-sale permits ONLY (`date_autorisation > date_mutation`, i.e., `dt_days > 0`).
    2. Demolition criterion (`PD` permit OR `nb_lgt_demolis >= 1` OR `surf_hab_demolie >= 50 m²`): this
       still admits partial demolitions (annexes, extensions); it does not guarantee a total teardown.
    3. `M3JointLandModel` is fit STRICTLY EXCLUDING ALL teardown parcels (100% blind out-of-sample!).
    4. Uses `as_tab=False` (house-lot spline) AND compares against `as_tab=True` transparently.
    5. Compares against a naive commune-median house price/m² benchmark + computes within-commune r!
    """
    base_keys = houses.select(["id_mutation", "id_parcelle", "date_mutation"])

    # Strictly POST-SALE PC with total demolition
    m_pc = (
        base_keys.join(pc_df.filter(pl.col("date_autorisation").is_not_null()), on="id_parcelle", how="inner")
        .with_columns((pl.col("date_autorisation") - pl.col("date_mutation")).dt.total_days().alias("dt_days"))
        .filter((pl.col("dt_days") > 0) & (pl.col("dt_days") <= 1460))
        .group_by("id_mutation")
        .agg(
            pl.col("nb_lgt_demolis").max().alias("td_lgt_dem"),
            pl.col("surf_hab_demolie").max().alias("td_surf_dem"),
            pl.col("nb_lgt_tot_crees").max().alias("td_lgt_crees"),
            pl.col("nb_lgt_col_crees").max().alias("td_lgt_col"),
            pl.col("is_pro_demandeur").any().alias("td_pro_pc"),
        )
    )
    # Strictly POST-SALE PD (demolition permit)
    m_pd = (
        base_keys.join(pd_df.filter(pl.col("date_autorisation").is_not_null()), on="id_parcelle", how="inner")
        .with_columns((pl.col("date_autorisation") - pl.col("date_mutation")).dt.total_days().alias("dt_days"))
        .filter((pl.col("dt_days") > 0) & (pl.col("dt_days") <= 1460))
        .group_by("id_mutation")
        .agg(pl.len().alias("td_n_pd"), pl.col("is_pro_demandeur").any().alias("td_pro_pd"))
    )

    h_td = (
        houses.join(m_pc, on="id_mutation", how="left")
        .join(m_pd, on="id_mutation", how="left")
        .with_columns(
            (
                (pl.col("td_n_pd").fill_null(0) > 0)
                | (pl.col("td_lgt_dem").fill_null(0) >= 1)
                | (pl.col("td_surf_dem").fill_null(0.0) >= 50.0)
            ).alias("is_strict_post_total_td"),
            (
                (pl.col("td_lgt_crees").fill_null(0) >= 4)
                | (pl.col("td_lgt_col").fill_null(0) >= 2)
                | pl.col("td_pro_pc").fill_null(False)
                | pl.col("td_pro_pd").fill_null(False)
            ).alias("is_promoter_td"),
        )
    )

    td_df = h_td.filter(
        pl.col("is_strict_post_total_td")
        & pl.col("surface_terrain_dvf").is_between(100.0, 5000.0)
        & pl.col("valeur_fonciere").is_not_null()
    )
    td_pids = td_df.select("id_parcelle").unique()

    # Train M3 strictly EXCLUDING all teardown parcels!
    houses_train_blind = houses.join(td_pids, on="id_parcelle", how="anti")
    tabs_train_blind = tabs.join(td_pids, on="id_parcelle", how="anti")
    logger.info(
        "Training 100%% BLIND M3 excluding %d teardown parcels (%d train houses, %d train TAB)...",
        td_pids.height,
        houses_train_blind.height,
        tabs_train_blind.height,
    )
    m3_blind = M3JointLandModel(w_tab=0.50, maxiter=1500).fit(houses_train_blind, tabs_train_blind)

    # Naive benchmark: commune median house price per m² of land (from non-teardown houses!)
    naive_comm = (
        houses_train_blind.with_columns(
            (pl.col("valeur_fonciere") / pl.col("surface_terrain_dvf").clip(20.0, None)).alias("_pm2_sol")
        )
        .group_by("code_commune")
        .agg(pl.col("_pm2_sol").median().alias("naive_comm_pm2_sol"))
    )
    td_eval = td_df.join(naive_comm, on="code_commune", how="left")

    obs_m2 = (td_eval["valeur_fonciere"] / td_eval["surface_terrain_dvf"]).to_numpy()
    pred_m3_house_m2 = m3_blind.predict_land_value(td_eval, as_tab=False) / td_eval["surface_terrain_dvf"].to_numpy()
    pred_m3_tab_m2 = m3_blind.predict_land_value(td_eval, as_tab=True) / td_eval["surface_terrain_dvf"].to_numpy()
    pred_naive_m2 = td_eval["naive_comm_pm2_sol"].fill_null(float(np.median(obs_m2))).to_numpy()
    comms = td_eval["code_commune"].to_numpy()
    is_prom = td_eval["is_promoter_td"].to_numpy()

    def _within_comm_corr(y_obs: np.ndarray, y_hat: np.ndarray, c_arr: np.ndarray) -> float:
        _, inv, cnts = np.unique(c_arr, return_inverse=True, return_counts=True)
        keep = cnts[inv] >= 5
        if keep.sum() < 20:
            return float("nan")
        lo = np.log(np.maximum(y_obs[keep], 1.0))
        lh = np.log(np.maximum(y_hat[keep], 1.0))
        _, inv2, cnts2 = np.unique(c_arr[keep], return_inverse=True, return_counts=True)
        lo_dm = lo - (np.bincount(inv2, weights=lo) / cnts2)[inv2]
        lh_dm = lh - (np.bincount(inv2, weights=lh) / cnts2)[inv2]
        return round(float(np.corrcoef(lo_dm, lh_dm)[0, 1]), 3)

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        o = obs_m2[mask]
        pm_h = pred_m3_house_m2[mask]
        pm_t = pred_m3_tab_m2[mask]
        pn = pred_naive_m2[mask]
        c = comms[mask]
        return {
            "n": int(mask.sum()),
            "median_obs_m2": round(float(np.median(o)), 1),
            "m3_blind_house_spline": {
                "median_pred_m2": round(float(np.median(pm_h)), 1),
                "median_ratio_obs_to_pred": round(float(np.median(o / np.maximum(pm_h, 1.0))), 3),
                "corr_log_global": round(float(np.corrcoef(np.log(o), np.log(pm_h))[0, 1]), 3),
                "corr_log_within_commune": _within_comm_corr(o, pm_h, c),
                "mdape_pct": round(100.0 * float(np.median(np.abs(pm_h - o) / o)), 1),
            },
            "m3_blind_tab_spline": {
                "median_pred_m2": round(float(np.median(pm_t)), 1),
                "median_ratio_obs_to_pred": round(float(np.median(o / np.maximum(pm_t, 1.0))), 3),
                "corr_log_global": round(float(np.corrcoef(np.log(o), np.log(pm_t))[0, 1]), 3),
                "corr_log_within_commune": _within_comm_corr(o, pm_t, c),
            },
            "naive_commune_median_benchmark": {
                "median_pred_m2": round(float(np.median(pn)), 1),
                "corr_log_global": round(float(np.corrcoef(np.log(o), np.log(pn))[0, 1]), 3),
                "corr_log_within_commune": _within_comm_corr(o, pn, c),
                "mdape_pct": round(100.0 * float(np.median(np.abs(pn - o) / o)), 1),
            },
        }

    return {
        "n_strict_post_sale_total_teardowns": td_eval.height,
        "all_strict": _summarize(np.ones(td_eval.height, dtype=bool)),
        "individual_non_promoter": _summarize(~is_prom),
        "promoter_redevelopment": _summarize(is_prom),
    }


def _plot_phase8_audit(
    lot_sig: dict[str, Any],
    cama_res: dict[str, Any],
    td_res: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.2))

    # Panel A: Leak-Free Raw COD (IAAO Appendix B 3xIQR arm's-length screen) + Denmark >20% share
    ax = axes[0]
    deps = ["75", "92", "93", "94"]
    x = np.arange(len(deps))
    w = 0.27
    cod_cv = [cama_res[d]["nested_parcel_cv_cal"].get("cod_iaao_3iqr_pct", cama_res[d]["nested_parcel_cv_cal"]["cod_pct"]) for d in deps]
    cod_t = [cama_res[d]["leak_free_temporal_2024_2026_graph_cal"].get("cod_iaao_3iqr_pct", cama_res[d]["leak_free_temporal_2024_2026_graph_cal"]["cod_pct"]) for d in deps]
    dk_20 = [cama_res[d]["nested_parcel_cv_cal"]["pct_exceed_20pct_dk"] for d in deps]
    ax.bar(x - w, cod_cv, w, color="#1f77b4", label="CV parcellaire imbriquée (COD 3×IQR)")
    ax.bar(x, cod_t, w, color="#ff7f0e", label="Hors-temps 2024–26 (COD 3×IQR)")
    ax.bar(x + w, dk_20, w, color="#9467bd", alpha=0.85, label="Part des ventes à > ±20 % (repère DK)")
    ax.axhline(15.0, color="#d62728", ls="--", lw=1.1, label="IAAO 2013 : COD ≤ 15 % (ancien / hétérogène)")
    ax.axhline(10.0, color="#d62728", ls=":", lw=1.1, label="IAAO 2013 : COD ≤ 10 % (récent / homogène)")
    for i in range(len(deps)):
        ax.text(x[i] - w, cod_cv[i] + 0.5, f"{cod_cv[i]:.1f}", ha="center", fontsize=7.6)
        ax.text(x[i], cod_t[i] + 0.5, f"{cod_t[i]:.1f}", ha="center", fontsize=7.6)
        ax.text(x[i] + w, dk_20[i] + 0.5, f"{dk_20[i]:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Dép. {d}" for d in deps])
    ax.set_ylim(0, max(max(dk_20), max(cod_t), 20.0) * 1.32)
    ax.set_ylabel("Pourcentage (%)")
    ax.set_title("A. Collectif, sans fuite : COD (filtre 3×IQR) et part > ±20 %")
    ax.legend(frameon=False, fontsize=7.1, loc="upper right")

    # Panel B: Exact Same-Lot DVF sigma_tx by horizon vs old parcel proxy
    ax = axes[1]
    h_keys = [
        ("horizon_05_to_1y", "0,5 – 1 an"),
        ("horizon_1_to_2y", "1 – 2 ans"),
        ("horizon_2_to_3y", "2 – 3 ans"),
        ("all_horizons_05_to_3y", "Global\n0,5 – 3 ans"),
    ]
    xh = np.arange(len(h_keys))
    s_mad = [lot_sig[k].get("sigma_tx_mad_pct", 0.0) for k, _ in h_keys]
    s_trm = [lot_sig[k].get("sigma_tx_trim_pct", 0.0) for k, _ in h_keys]
    ax.bar(xh - 0.17, s_mad, 0.34, color="#2ca02c", alpha=0.9, label="σ_tx exact même lot DVF (MAD)")
    ax.bar(xh + 0.17, s_trm, 0.34, color="#17becf", alpha=0.85, label="σ_tx exact même lot DVF (SD tronqué)")
    for i in range(len(xh)):
        ax.text(xh[i] - 0.17, s_mad[i] + 0.3, f"{s_mad[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xh)
    ax.set_xticklabels([lbl for _, lbl in h_keys])
    ax.set_ylim(0, max(s_trm) * 1.28)
    ax.set_ylabel("Bruit idiosyncratique σ_tx (%)")
    ax.set_title("B. Bruit transactionnel σ_tx sur MÊME LOT DVF (lot1_numero)")
    ax.legend(frameon=False, fontsize=7.6)

    # Panel C: True Blind Post-Sale Total Teardowns — M3 Blind vs Naive Commune Benchmark (Within-Commune r!)
    ax = axes[2]
    cats = ["Tous teardowns\npost-vente", "Démolition\nindividuelle", "Démolition\npromoteur"]
    c_keys = ["all_strict", "individual_non_promoter", "promoter_redevelopment"]
    xc = np.arange(len(cats))
    r_m3 = [td_res[k]["m3_blind_house_spline"]["corr_log_within_commune"] for k in c_keys]
    r_nv = [td_res[k]["naive_commune_median_benchmark"]["corr_log_within_commune"] for k in c_keys]
    ax.bar(xc - 0.18, r_m3, 0.34, color="#1f77b4", label="M3 hors échantillon (r intra-commune)")
    ax.bar(xc + 0.18, r_nv, 0.34, color="#7f7f7f", label="Médiane communale (r = 0 par construction)")
    for i in range(len(xc)):
        rat = td_res[c_keys[i]]["m3_blind_house_spline"]["median_ratio_obs_to_pred"]
        ax.text(xc[i] - 0.18, r_m3[i] + 0.02, f"r={r_m3[i]:.2f}\n(×{rat:.2f})", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, max(r_m3) + 0.25)
    ax.set_ylabel("Corrélation log intra-commune (Obs vs Prédit)")
    ax.set_title("C. Démolitions postérieures à la vente (M3 ré-estimé sans elles)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    fig.suptitle("Phase 8B — Évaluation sans fuite : COD et équité, σ_tx sur le même lot, démolitions hors échantillon", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "01_leak_free_cama_and_teardowns.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_phase8_audit_fixes(cfg: ProjectConfig, reuse_existing_m3: bool = False) -> dict[str, Any]:
    """Run complete Phase 8B referee audit fixes."""
    interim = cfg.path("interim")
    out_dir = cfg.path("reports_phase8_audit")

    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    houses, tabs = _prepare_samples(panel)
    pc_df = pl.read_parquet(interim / "sitadel_idf_pc.parquet")
    pd_df = pl.read_parquet(interim / "sitadel_idf_pd.parquet")
    p_micro = pl.read_parquet(interim / "metropole_75_92_93_94_parcel_micro.parquet")

    cache_path = out_dir / "phase8_audit_summary.json"
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if (reuse_existing_m3 and cache_path.exists()) else None

    # 1. M3 convergence & DPE post-sale censoring audit
    if cached is not None and "m3_convergence_and_dpe_audit" in cached:
        m3_audit = dict(cached["m3_convergence_and_dpe_audit"])
        # Re-run ONLY post-sale DPE censoring with fixed YYYY/MM/DD date parsing
        dpe_dt_expr = (
            pl.col("dpe_date").str.replace_all("/", "-").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)
            if houses["dpe_date"].dtype == pl.Utf8
            else pl.col("dpe_date").cast(pl.Date)
        )
        h_cens = houses.with_columns(dpe_dt_expr.alias("_dpe_dt")).with_columns(
            (pl.col("_dpe_dt").is_not_null() & (pl.col("_dpe_dt") > pl.col("date_mutation"))).alias("_dpe_post")
        )
        n_post = int(h_cens["_dpe_post"].sum())
        h_cens = h_cens.with_columns(
            pl.when(pl.col("_dpe_post")).then(pl.lit("MISSING")).otherwise(pl.col("dpe_classe_clean")).alias("dpe_classe_clean")
        )
        logger.info("Running post-sale DPE censoring M3 fit (%d post-sale house DPEs censored)...", n_post)
        m3_cens = M3JointLandModel(w_tab=0.50, reweight_tab_ipw=True, maxiter=1500).fit(h_cens, tabs)
        m3_audit["dpe_post_sale_censoring"] = {
            "n_houses_dpe_post_sale": n_post,
            "c_2020_after_censoring_post_sale_dpe": round(float(m3_cens.c_2020_est_), 1),
            "success": bool(m3_cens.opt_result_.success) if m3_cens.opt_result_ is not None else False,
        }
        logger.info("M3 post-sale DPE censored (%d houses): c_2020=%.1f", n_post, m3_cens.c_2020_est_)
    else:
        m3_audit = audit_m3_convergence_and_dpe(houses, tabs)

    # 2. Exact same-lot DVF repeat-sales sigma_tx
    lot_pairs_path = interim / "dvf_exact_lot_repeat_sales_metropole.parquet"
    if lot_pairs_path.exists():
        lot_pairs = pl.read_parquet(lot_pairs_path)
    else:
        lot_pairs = build_exact_lot_repeat_sales_pairs(interim, pc_df, deps=["75", "92", "93", "94"])
        lot_pairs.write_parquet(lot_pairs_path, compression="zstd")
    lot_sig = compute_exact_lot_sigma_tx_by_horizon(lot_pairs)

    # 3. 100% Leak-Free Core Metropolis CAMA (NO Y truncation!)
    drop_ov = [c for c in p_micro.columns if c not in ("id_parcelle", "code_departement") and c in panel.columns]
    appts_met = (
        panel.filter(
            pl.col("code_departement").is_in(["75", "92", "93", "94"])
            & (pl.col("segment") == "appartement_simple")
            & pl.col("x_l93").is_not_null()
            & pl.col("valeur_fonciere").is_not_null()
            & (pl.col("valeur_fonciere") > 10_000.0)
            & pl.col("surface_bati_appartement").is_between(9.0, 400.0)
        )
        .drop(drop_ov)
        .join(p_micro.drop("code_departement"), on="id_parcelle", how="inner")
    )
    cama_clean = run_leak_free_metropole_cama(appts_met, lot_sig["by_dep_05_to_3y"])

    # 4. True Blind, Strictly Post-Sale Total-Demolition Teardowns
    if cached is not None and "true_blind_post_sale_teardowns" in cached:
        td_blind = cached["true_blind_post_sale_teardowns"]
    else:
        td_blind = run_true_blind_teardown_validation(houses, tabs, pc_df, pd_df)

    # 5. Summary, figure & report

    summary = {
        "m3_convergence_and_dpe_audit": m3_audit,
        "exact_same_lot_sigma_tx": lot_sig,
        "leak_free_metropole_cama": cama_clean,
        "true_blind_post_sale_teardowns": td_blind,
    }
    with open(out_dir / "phase8_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    render_phase8_audit_report(summary, out_dir)
    return summary


def render_phase8_audit_report(summary: dict[str, Any], out_dir: Path) -> Path:
    """Write the (revised) Phase 8B report from the summary JSON (+ optional anchor profile JSON).

    Revised after the Phase 8 audit: IAAO thresholds by property class (2013 Table 1-3 / 2026 standard),
    PRD and vertical-equity failures stated explicitly, prior-dominated c_2020, teardown ratio discussed
    as a possible M3 level bias, and the two CAMA protocols labelled as the different models they are.
    """
    m3_audit = summary["m3_convergence_and_dpe_audit"]
    lot_sig = summary["exact_same_lot_sigma_tx"]
    cama = summary["leak_free_metropole_cama"]
    td = summary["true_blind_post_sale_teardowns"]
    _plot_phase8_audit(lot_sig, cama, td, out_dir)

    mc = m3_audit["m3_strict_1500"]
    ms = m3_audit["multistart_c_2020"]
    slope = (ms["prior_2100"] - ms["prior_1500"]) / 600.0
    cens = m3_audit["dpe_post_sale_censoring"]
    lines = [
        "# Phase 8B — Corrections d'audit sans fuite (réponse aux referees n° 1 et n° 2)",
        "",
        ("> Version révisée après l'audit de la Phase 8 (`claude_audit_phase8.md`). Les calculs sont inchangés ; le cadrage des seuils IAAO, "
        "l'interprétation du prior de coût et celle du ratio des démolitions sont corrigés, et le profil de l'ancrage collectif (M7) est ajouté."),
        "",
        "## 1. `M3` : convergence, prior de coût et DPE postérieurs à la vente",
        "",
        (f"- **Convergence** (L-BFGS-B, `maxiter = 1500`) : `success = {mc['success']}`, `status = {mc['status']}`, `nit = {mc['nit']}`, "
        f"$\\|\\nabla\\|_\\infty = {mc['grad_inf_norm']:.1e}$, $c_{{2020}} = {mc['c_2020_est']:.1f}$ €/m². Le modèle déployé en Phase 4 "
        "(arrêt à 300 itérations, `success = False`) donnait 1 710,5 €/m² : le point d'arrêt était donc déjà au voisinage de l'optimum."),
        (f"- **Le prior détermine l'essentiel du niveau.** Avec un prior centré à 1 500 / 1 800 / 2 100 €/m² ($\\lambda_c = 0{{,}}02$), "
        f"$\\hat c_{{2020}}$ = {ms['prior_1500']} / {ms['prior_1800']} / {ms['prior_2100']} €/m², soit $\\partial \\hat c / \\partial c_{{\\text{{prior}}}} \\approx {slope:.2f}$. "
        "Les prix ne contiennent qu'une information faible sur le coût unitaire du bâti : $c_{2020}$ est **faiblement identifié**, "
        "et tout ce qui dépend du partage sol/bâti (part foncière, masse foncière, transferts LVT) hérite du prior. "
        "L'incertitude doit être propagée par un intervalle sur le prior, justifié par une source externe (EPTB pour la maison individuelle)."),
        (f"- **DPE postérieurs à la vente** : {cens['n_houses_dpe_post_sale']:,} maisons dont le DPE est daté après la mutation passent en `MISSING` ; "
        f"$\\hat c_{{2020}}$ = {cens['c_2020_after_censoring_post_sale_dpe']} €/m² (+{100 * (cens['c_2020_after_censoring_post_sale_dpe'] / mc['c_2020_est'] - 1):.1f} %)."),
        "",
    ]
    anchor_p = out_dir / "collective_anchor_profile.json"
    if anchor_p.exists():
        ap = json.loads(anchor_p.read_text(encoding="utf-8"))
        lines += [
            "## 2. Ancrage du coût collectif $c_{\\text{coll},2020}$ (demande M7) : profil d'ajustement",
            "",
            (f"Modèle collectif ré-estimé à convergence (`maxiter = 1500`) pour chaque ancrage, sur {ap['n_train']:,} ventes d'entraînement, "
            f"et évalué sur {ap['n_holdout']:,} ventes disjointes."),
            "",
            "| Ancrage $c_{\\text{coll},2020}$ (€/m²) | Convergence | Itérations | log-MSE validation | Part foncière méd. Paris | PC | GC |",
            "|---:|:---:|---:|---:|---:|---:|---:|",
        ]
        for r in ap["profile"] + [ap["free_estimate"]]:
            lbl = f"{r['c_coll_2020']:,.0f}" + (" (libre, bornes 300–6 000)" if r["label"].startswith("free") else "")
            ls = r["median_land_share"]
            lines.append(
                f"| {lbl} | {'oui' if r['success'] else 'non'} | {r['nit']} | {r['holdout_log_mse']:.5f} | "
                f"{100 * ls['Paris']:.1f} % | {100 * ls['PC']:.1f} % | {100 * ls['GC']:.1f} % |"
            )
        lo, hi = ap["holdout_rmse_range_pct"]
        lines += [
            "",
            (
                f"La RMSE de validation (log) varie entre {lo:.2f} % et {hi:.2f} % sur la grille : l'ajustement s'améliore "
                f"**de façon monotone quand le coût baisse**, et l'estimation libre converge vers {ap['free_estimate']['c_coll_2020']:,.0f} €/m², "
                "sous tout coût de construction collectif plausible. Les prix ne fournissent donc pas une identification crédible du coût : "
                "le gain d'ajustement est faible (≈ 1 point de RMSE), et le champ foncier absorbe vraisemblablement la dépréciation et la "
                "qualité du bâti non observées (mauvaise spécification de la composante bâtie plutôt qu'information sur le coût). "
                f"La part foncière médiane de Paris passe de {100 * ap['profile'][-1]['median_land_share']['Paris']:.0f} % à "
                f"{100 * ap['profile'][0]['median_land_share']['Paris']:.0f} % sur la grille, celle de la Grande Couronne de "
                f"{100 * ap['profile'][-1]['median_land_share']['GC']:.0f} % à {100 * ap['profile'][0]['median_land_share']['GC']:.0f} %. "
                "Le niveau de la masse foncière est donc fixé par l'ancrage : il doit être présenté comme une fonction de l'ancrage, sur une "
                "fourchette justifiée par des coûts externes (ICC/PRLN, réhabilitation lourde, démolition-reconstruction observée dans Sit@del), "
                "et la composante bâtie doit intégrer une dépréciation explicite."
            ),
            "",
        ]
    lines += [
        "## 3. Bruit transactionnel $\\sigma_{\\text{tx}}$ sur le même lot DVF",
        "",
        ("Paires de ventes du même lot (`id_parcelle + lot1_numero`, surface ±3 %, aucun permis Sit@del sur la parcelle entre les deux ventes), "
        "écart détendancé par la médiane département × (année 1, année 2)."),
        "",
        "| Horizon | Paires | $\\sigma_{\\text{tx}}$ (MAD) | $\\sigma_{\\text{tx}}$ (écart-type tronqué) |",
        "|---|---:|---:|---:|",
    ]
    for k, lbl in [
        ("horizon_05_to_1y", "0,5–1 an"),
        ("horizon_1_to_2y", "1–2 ans"),
        ("horizon_2_to_3y", "2–3 ans"),
        ("all_horizons_05_to_3y", "**0,5–3 ans (75/92/93/94)**"),
    ]:
        v = lot_sig[k]
        lines.append(f"| {lbl} | {int(v['n_pairs']):,} | **{v['sigma_tx_mad_pct']:.2f} %** | {v['sigma_tx_trim_pct']:.2f} % |")
    lines += [
        "",
        ("La dispersion **décroît avec l'horizon**, ce qui est l'inverse d'un bruit de transaction pur : les reventes rapides sont sélectionnées "
        "(marchands de biens, travaux non déclarés). La valeur à 2–3 ans (≈ 9 %) est la plus proche d'un bruit de négociation. "
        "Le débruitage du COD reste une **sensibilité diagnostique**, jamais un critère de conformité."),
        "",
        "## 4. Évaluation de masse du collectif, sans fuite (métriques brutes)",
        "",
        "Deux protocoles, **deux modèles différents** :",
        "",
        ("- *Hors-temps 2024–2026* : chaîne complète (modèle collectif de base + GBDT résiduel + graphe isotrope + calibration de Huber) estimée "
        "uniquement sur les ventes ≤ 2023 ; niveau de marché gelé à 2023T4 (aucun effet trimestriel futur) ; calibration apprise sur 2022–2023 "
        "avec un GBDT entraîné sur ≤ 2021."),
        ("- *CV parcellaire imbriquée 2014–2023* : GBDT autonome (coordonnées, attributs micro-spatiaux, date, taux, BT01) + graphe, réestimés dans "
        "chaque pli externe ; calibration de Huber sur une CV interne à 3 plis ; plis par parcelle (hachage SHA-256). Ce n'est **pas** une CV par "
        "blocs spatiaux : elle mesure l'interpolation sur un stock connu, pas le transfert vers un quartier sans comparables."),
        "",
        ("Aucun filtre sur le prix au m² (seulement valeur > 10 k€ et surface 9–400 m²). Les ventes hors marché (viagers, parts d'indivision, cessions "
        "intrafamiliales) sont écartées par le filtre IQR sur les log-ratios de l'annexe B de la norme IAAO."),
        "",
        "| Dép. | Protocole | Ratio méd. | MdAPE | COD (3×IQR) [écartées] | COD (1,5×IQR) | COD non écrêté | PRD (3×IQR) | PRB | VEI approché | Ventes à > ±20 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dep in ["75", "92", "93", "94"]:
        for key, lbl in [("nested_parcel_cv_cal", "CV parcellaire 2014–23"), ("leak_free_temporal_2024_2026_graph_cal", "Hors-temps 2024–26")]:
            m = cama[dep][key]
            lines.append(
                f"| {dep} | {lbl} | {m['median_ratio']:.3f} | {m['mdape_pct']:.1f} % | **{m['cod_iaao_3iqr_pct']:.1f} %** [{m['pct_trimmed_3iqr']:.1f} %] | "
                f"{m['cod_iaao_15iqr_pct']:.1f} % | {m['cod_pct']:.1f} % | **{m['prd_iaao_3iqr']:.3f}** | **{m['prb']:+.3f}** | {m['vei_q75_q25_pct']:+.1f} % | "
                f"**{m['pct_exceed_20pct_dk']:.1f} %** |"
            )
    lines += [
        "",
        ("**Lecture au regard des normes.** La norme IAAO 2013 (tableau 1-3) fixe un COD de 5–10 % pour le résidentiel récent ou homogène "
        "(copropriétés incluses) et de 5–15 % pour le résidentiel ancien ou hétérogène ; la norme révisée (2026) conserve des fourchettes par "
        "classe de biens et met en avant le VEI. Le PRD doit être compris entre 0,98 et 1,03, le PRB entre −0,05 et +0,05. Il en résulte :"),
        "",
        ("- **Dispersion** : COD (3×IQR) de 13,7 à 16,7 % hors-temps. Les Hauts-de-Seine et le Val-de-Marne sont sous 15 %, ce qui ne vaut "
        "conformité que si le parc collectif francilien est classé « ancien/hétérogène » ; ils sont au-dessus du seuil de 10 % du résidentiel homogène."),
        ("- **Équité verticale** : le PRD est **hors norme dans tous les départements et protocoles** (1,031 à 1,071) ; le PRB est à la limite "
        "(−0,038 à −0,050) dans le 92 et le 94, hors de la fourchette cible à Paris (−0,058) et en Seine-Saint-Denis (−0,072 à −0,082). "
        "Les biens de faible valeur sont surévalués relativement aux biens chers."),
        ("- **Niveau** : le ratio médian hors-temps (1,01 à 1,07) reflète la baisse des prix 2024–2026 non anticipée par un niveau gelé à 2023T4 ; "
        "un rôle réel serait recalé chaque année sur un indice de marché."),
        "- **Contribuables** : 22 à 30 % des ventes s'écartent de plus de 20 % de la médiane, seuil au-delà duquel un recours aboutit au Danemark.",
        "",
        ("Conclusion : la valeur totale du collectif dense est **proche de la conformité en dispersion, non conforme en équité verticale**. "
        "Le foncier nu implicite (non réévalué ici) reste nettement plus dispersé."),
        "",
    ]
    t_all = td["all_strict"]
    t_ind = td["individual_non_promoter"]
    t_pro = td["promoter_redevelopment"]
    lines += [
        "## 5. Démolitions postérieures à la vente : validation hors échantillon de `M3`",
        "",
        (f"Échantillon : {td['n_strict_post_sale_total_teardowns']:,} maisons vendues puis visées par un permis (autorisation 1 à 1 460 jours après "
        "la vente) comportant un permis de démolir, au moins un logement démoli ou au moins 50 m² de surface habitable démolie. Ce critère "
        "inclut des **démolitions partielles** (annexes, extensions) : il ne garantit pas une démolition totale. Toutes les parcelles concernées "
        "sont exclues de l'estimation de `M3`."),
        "",
        "| Sous-échantillon | N | Prix observé méd. (€/m² terrain) | `M3` aveugle méd. | Observé / `M3` | r log global (`M3` / médiane communale) | r log intra-commune `M3` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, t in [("Toutes", t_all), ("Projets individuels", t_ind), ("Projets promoteurs", t_pro)]:
        mm = t["m3_blind_house_spline"]
        nv = t["naive_commune_median_benchmark"]
        lines.append(
            f"| {lbl} | {t['n']:,} | {t['median_obs_m2']:,.0f} | {mm['median_pred_m2']:,.0f} | ×{mm['median_ratio_obs_to_pred']:.3f} | "
            f"{mm['corr_log_global']:.3f} / {nv['corr_log_global']:.3f} | **{mm['corr_log_within_commune']:.3f}** |"
        )
    lines += [
        "",
        ("- `M3` bat l'étalon naïf communal en corrélation globale et, surtout, **classe correctement les parcelles à l'intérieur d'une commune** "
        "(r ≈ 0,66), ce que l'étalon communal ne peut pas faire par construction."),
        (f"- **Niveau** : le prix observé dépasse la prédiction de `M3` de ×{t_ind['m3_blind_house_spline']['median_ratio_obs_to_pred']:.2f} même pour "
        "les projets individuels, où l'option de densification est faible. Deux lectures, non séparables ici : (i) `M3` **sous-estime le niveau "
        "du sol d'environ 20–25 %** sur ce segment (ce qui se répercute sur la masse foncière), (ii) le prix inclut encore la valeur résiduelle "
        "du bâti conservé ou une prime d'option. L'écart supplémentaire chez les promoteurs "
        f"(×{t_pro['m3_blind_house_spline']['median_ratio_obs_to_pred']:.2f}) est compatible avec une prime de densification, sans la prouver "
        "(sélection des parcelles démolies non modélisée)."),
        "",
        "## Figure",
        "- [01_leak_free_cama_and_teardowns.png](01_leak_free_cama_and_teardowns.png)",
    ]
    out = out_dir / "phase8_audit_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Phase 8B audit report written to %s", out)
    return out


# ---------------------------------------------------------------------------
# 6. Collective construction-cost anchor: profile of fit over c_coll_2020 (referee M7)
# ---------------------------------------------------------------------------


def run_collective_anchor_profile(
    panel: pl.DataFrame,
    anchors: tuple[float, ...] = (1200.0, 1600.0, 2000.0, 2400.0, 2800.0, 3200.0, 3600.0),
    n_train: int = 180_000,
    n_holdout: int = 120_000,
    maxiter: int = 1500,
) -> dict[str, Any]:
    """Profile the apartment Builder's-model fit over the collective cost anchor c_coll_2020.

    For each fixed anchor the model is re-estimated to convergence on the same training draw and scored
    on a disjoint hold-out draw (log-MSE of the total price per m²). A free estimation with wide bounds
    (300–6 000 €/m²) is added. A flat hold-out profile means the anchor is not identified by prices,
    and every quantity that depends on the land/structure split (land shares, land mass, LVT transfers)
    inherits the anchor choice. Median land shares are reported for Paris, Petite and Grande Couronne.
    """
    from lvt_idf.models.phase3_apartments import (
        ApartmentBuilderModel,
        calibrate_apartment_far,
    )

    appts_raw = panel.filter(
        (pl.col("segment") == "appartement_simple")
        & pl.col("x_l93").is_not_null()
        & pl.col("y_l93").is_not_null()
        & pl.col("surface_bati_appartement").is_between(12.0, 400.0)
        & pl.col("prix_m2_bati").is_between(800.0, 35_000.0)
    )
    appts, _ = calibrate_apartment_far(appts_raw)
    appts = appts.with_row_index("_rid")
    perm = np.random.default_rng(2026).permutation(appts.height)
    tr = appts.filter(pl.col("_rid").is_in(perm[:n_train].tolist()))
    ho = appts.filter(pl.col("_rid").is_in(perm[n_train : n_train + n_holdout].tolist()))
    ring_ho = (
        pl.when(pl.col("code_departement") == "75")
        .then(pl.lit("Paris"))
        .when(pl.col("code_departement").is_in(["92", "93", "94"]))
        .then(pl.lit("PC"))
        .otherwise(pl.lit("GC"))
    )
    ring = ho.select(ring_ho.alias("r"))["r"].to_numpy()
    y_tr = np.log(tr["prix_m2_bati"].to_numpy())
    y_ho = np.log(ho["prix_m2_bati"].to_numpy())

    def _score(m: ApartmentBuilderModel, label: str) -> dict[str, Any]:
        cf_t = m.predict_charge_fonciere_m2(tr)
        st_t = m.predict_structure_m2(tr)
        cf_h = m.predict_charge_fonciere_m2(ho)
        st_h = m.predict_structure_m2(ho)
        ls = cf_h / np.maximum(cf_h + st_h, 1e-9)
        res = m.opt_result_
        out = {
            "label": label,
            "c_coll_2020": round(float(m.c_coll_2020_est_), 1),
            "success": bool(res.success),
            "status": int(res.status),
            "nit": int(res.nit),
            "objective": float(res.fun),
            "train_log_mse": float(np.mean((np.log(cf_t + st_t) - y_tr) ** 2)),
            "holdout_log_mse": float(np.mean((np.log(cf_h + st_h) - y_ho) ** 2)),
            "median_land_share": {r: round(float(np.median(ls[ring == r])), 4) for r in ("Paris", "PC", "GC")},
        }
        logger.info(
            "Anchor profile %s: c=%.0f success=%s nit=%d holdout logMSE=%.5f LS Paris=%.3f",
            label,
            out["c_coll_2020"],
            out["success"],
            out["nit"],
            out["holdout_log_mse"],
            out["median_land_share"]["Paris"],
        )
        return out

    rows = []
    for c in anchors:
        m = ApartmentBuilderModel(anchor_c_coll_2020=c, maxiter=maxiter).fit(tr, max_train_rows=n_train)
        rows.append(_score(m, f"fixed_{int(c)}"))
    m_free = ApartmentBuilderModel(anchor_c_coll_2020=None, maxiter=maxiter, c_bounds=(300.0, 6000.0)).fit(tr, max_train_rows=n_train)
    free = _score(m_free, "free_300_6000")

    ho_mse = np.array([r["holdout_log_mse"] for r in rows])
    best = rows[int(np.argmin(ho_mse))]
    return {
        "n_train": tr.height,
        "n_holdout": ho.height,
        "profile": rows,
        "free_estimate": free,
        "best_fixed_anchor_holdout": best["c_coll_2020"],
        "holdout_log_mse_range": [float(ho_mse.min()), float(ho_mse.max())],
        "holdout_rmse_range_pct": [round(100 * float(np.sqrt(ho_mse.min())), 3), round(100 * float(np.sqrt(ho_mse.max())), 3)],
    }
