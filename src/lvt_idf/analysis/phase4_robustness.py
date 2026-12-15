"""Phase 4 Referee Robustness Checks:
1. Repeat-Sales (Case-Shiller / Bailey-Muth-Nourse) on 42k+ IDF mono-parcelle house parcels:
   - Eliminates 100% of unobserved fixed building/location quality via first-differencing.
   - Verifies quarterly time index & ECB monetary transmission against M3.
   - Quantifies irreducible idiosyncratic transaction noise (lower bound on parcel COD).
2. Construction-cost sensitivity matrix on full IDF LVT simulation:
   - Low (c_house=1500, c_coll=2000), Central (1710 / 2400), High (2000 / 2800).
3. Real municipal TFPB 2025 (DGFiP REI) vs Revenue-Neutral Regional & Municipal LVT.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
import statsmodels.api as sm

from lvt_idf.analysis.phase3_lvt_simulation import _solve_post_cap_rate

logger = logging.getLogger(__name__)


def run_repeat_sales_robustness(
    houses: pl.DataFrame,
    ecb_monthly: pl.DataFrame,
    q_m3_series: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Estimate Bailey-Muth-Nourse repeat-sales quarterly index on mono-parcelle houses.

    Filters out pairs < 180 days apart (flip/correction artifacts) and pairs where reported
    `surface_bati_maison` changed by > 5% (major extensions/rebuilds).
    """
    mono = (
        houses.filter(
            pl.col("is_mono_parcelle")
            & pl.col("id_parcelle").is_not_null()
            & (pl.col("n_ventes_maison_parcelle") >= 2)
        )
        .select(
            "id_parcelle",
            "date_mutation",
            "annee",
            "trimestre",
            "couronne",
            "valeur_fonciere",
            "surface_bati_maison",
        )
        .sort(["id_parcelle", "date_mutation"])
    )

    # Create consecutive repeat-sale pairs (t1 -> t2) on the exact same parcel
    pairs = (
        mono.with_columns(
            pl.col("date_mutation").shift(1).over("id_parcelle").alias("date_1"),
            pl.col("annee").shift(1).over("id_parcelle").alias("annee_1"),
            pl.col("trimestre").shift(1).over("id_parcelle").alias("trimestre_1"),
            pl.col("valeur_fonciere").shift(1).over("id_parcelle").alias("prix_1"),
            pl.col("surface_bati_maison").shift(1).over("id_parcelle").alias("sb_1"),
        )
        .filter(pl.col("date_1").is_not_null())
        .with_columns(
            (pl.col("date_mutation") - pl.col("date_1")).dt.total_days().alias("gap_days"),
            ((pl.col("surface_bati_maison") - pl.col("sb_1")).abs() / pl.col("sb_1")).alias("sb_rel_diff"),
            (pl.col("valeur_fonciere") / pl.col("prix_1")).log().alias("d_log_p"),
            (pl.col("annee_1").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre_1").cast(pl.Utf8)).alias("q1"),
            (pl.col("annee").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre").cast(pl.Utf8)).alias("q2"),
        )
        .filter(
            (pl.col("gap_days") >= 180)
            & (pl.col("sb_rel_diff") <= 0.05)
            & (pl.col("d_log_p").abs() <= 1.2)
            & (pl.col("q1") != pl.col("q2"))
        )
    )

    all_qs = sorted(set(pairs["q1"].to_list()) | set(pairs["q2"].to_list()))
    ref_q = "2020Q1"
    est_qs = [q for q in all_qs if q != ref_q]
    q_to_col = {q: idx for idx, q in enumerate(est_qs)}

    n_pairs = pairs.height
    n_q = len(est_qs)
    X = np.zeros((n_pairs, n_q), dtype=np.float64)
    q1_list = pairs["q1"].to_list()
    q2_list = pairs["q2"].to_list()
    for i, (q1, q2) in enumerate(zip(q1_list, q2_list)):
        if q2 in q_to_col:
            X[i, q_to_col[q2]] = 1.0
        if q1 in q_to_col:
            X[i, q_to_col[q1]] = -1.0

    y = pairs["d_log_p"].to_numpy()
    # Case-Shiller WLS / OLS (ordinary least squares on exact repeat-sale log differences)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta

    # Idiosyncratic single-transaction dispersion (sigma_e / sqrt(2)) and implied theoretical min COD!
    # For pair diff e_2 - e_1 with independent errors, Var(e_2 - e_1) = 2 * sigma_tx^2
    # Also compute gap-adjusted short-horizon (<2yr) pair dispersion to isolate pure negotiation/state noise
    short_m = (pairs["gap_days"] <= 730).to_numpy()
    sigma_pair_all = float(np.std(resid))
    sigma_tx_all = sigma_pair_all / np.sqrt(2.0)
    sigma_tx_short = float(np.std(resid[short_m]) / np.sqrt(2.0)) if short_m.sum() > 50 else sigma_tx_all
    mad_tx_all = float(np.mean(np.abs(resid)) / np.sqrt(2.0))
    implied_min_cod_total_pct = 100.0 * mad_tx_all
    # Since land share ~ 0.50 on houses, transaction noise amplified onto land residual is roughly / land_share
    implied_min_cod_land_pct = implied_min_cod_total_pct / 0.50

    rs_rows = [{"quarter": ref_q, "rs_log_idx": 0.0, "rs_house_idx_2020q1": 100.0}]
    for q, b in zip(est_qs, beta):
        rs_rows.append({"quarter": q, "rs_log_idx": float(b), "rs_house_idx_2020q1": 100.0 * float(np.exp(b))})
    rs_df = pl.DataFrame(rs_rows).sort("quarter")

    # Join with Phase 2 quarterly ECB + M3 land series
    merged = (
        q_m3_series.join(rs_df, on="quarter", how="inner")
        .sort("quarter")
        .with_columns(
            (pl.col("rs_log_idx") - pl.col("rs_log_idx").shift(4)).alias("d4_rs_house"),
            # Implied Repeat-Sales Bare Land YoY growth:
            # Since P = V_L + V_B with mean Land Share s_L ~ 0.48 on IDF houses:
            # d log P ≈ s_L * d log V_L + (1 - s_L) * d log BT01  =>  d log V_L ≈ (d log P - (1-s_L)*d log BT01)/s_L
            (
                (
                    (pl.col("rs_log_idx") - pl.col("rs_log_idx").shift(4))
                    - 0.52 * pl.col("d4_log_bt01")
                )
                / 0.48
            ).alias("d4_rs_implied_land"),
        )
    )

    sub = merged.drop_nulls(subset=["d4_rs_house", "d4_mortgage_lag4m", "d4_log_land"])
    corr_yoy_house = float(np.corrcoef(sub["d4_rs_house"].to_numpy(), sub["d4_log_house"].to_numpy())[0, 1])
    corr_yoy_land = float(np.corrcoef(sub["d4_rs_implied_land"].to_numpy(), sub["d4_log_land"].to_numpy())[0, 1])

    # HAC regression of Repeat-Sales house & implied-land YoY growth on mortgage rate (lag 4m)
    X_mir = sm.add_constant(sub["d4_mortgage_lag4m"].to_numpy())
    fit_rs_h = sm.OLS(sub["d4_rs_house"].to_numpy(), X_mir).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    fit_rs_l = sm.OLS(sub["d4_rs_implied_land"].to_numpy(), X_mir).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    summary = {
        "n_repeat_pairs_clean": int(n_pairs),
        "n_unique_parcels": int(pairs.select(pl.col("id_parcelle").n_unique()).item()),
        "median_gap_years": float(pairs["gap_days"].median()) / 365.25,
        "sigma_tx_idiosyncratic_log": sigma_tx_all,
        "sigma_tx_short_horizon_log": sigma_tx_short,
        "implied_min_cod_house_pct": implied_min_cod_total_pct,
        "implied_min_cod_land_pct": implied_min_cod_land_pct,
        "corr_yoy_rs_vs_hedonic_house": corr_yoy_house,
        "corr_yoy_rs_implied_land_vs_m3": corr_yoy_land,
        "rs_house_mir_semi_elast": float(fit_rs_h.params[1]),
        "rs_house_mir_se_hac": float(fit_rs_h.bse[1]),
        "rs_implied_land_mir_semi_elast": float(fit_rs_l.params[1]),
        "rs_implied_land_mir_se_hac": float(fit_rs_l.bse[1]),
    }
    logger.info(
        "Repeat Sales (%s clean pairs): corr(RS_land, M3_land)=%.3f | RS house d(logP)/d(MIR)=%+.3f (±%.3f) | RS implied land=%+.3f (±%.3f) | min house COD=%.1f%%",
        f"{n_pairs:,}",
        corr_yoy_land,
        summary["rs_house_mir_semi_elast"],
        summary["rs_house_mir_se_hac"],
        summary["rs_implied_land_mir_semi_elast"],
        summary["rs_implied_land_mir_se_hac"],
        implied_min_cod_total_pct,
    )
    return merged, summary


def run_cost_sensitivity_lvt(
    val_stock_central: pl.DataFrame,
    eta_mir: float = -0.0515,
    target_revenue_eur: float = 10_000_000_000.0,
) -> list[dict[str, Any]]:
    """Test sensitivity of aggregate IDF bare land stock, Land Share, and D1->D10 progressivity
    across Low / Central / High construction cost assumptions while keeping total V_total constant.

    When structure cost is scaled by factor `k_b` (keeping total property value V_total fixed to
    observed market prices), bare land value adjusts cleanly as:
        V_L(k_b) = max(0.05 * V_total, V_total - k_b * V_B_central)
    """
    scenarios = [
        ("Bas (c_mais≈1450 / c_coll=2000)", 1450.0 / 1711.0, 2000.0 / 2400.0),
        ("Central (c_mais≈1710 / c_coll=2400)", 1.0, 1.0),
        ("Haut (c_mais≈2000 / c_coll=2800)", 2000.0 / 1711.0, 2800.0 / 2400.0),
    ]

    # Precompute income decile assignment once on valid Filosofi rows
    inc_mask = val_stock_central["filo_rev_moy_ind"].is_not_null().to_numpy()
    rev_all = val_stock_central["filo_rev_moy_ind"].to_numpy()
    q_edges = np.quantile(rev_all[inc_mask], np.linspace(0.0, 1.0, 11))
    dec_arr = np.full(val_stock_central.height, -1, dtype=np.int32)
    dec_arr[inc_mask] = np.clip(np.searchsorted(q_edges[1:-1], rev_all[inc_mask], side="right") + 1, 1, 10)

    is_house = (val_stock_central["stock_type"] == "maison").to_numpy()
    is_paris = (val_stock_central["code_departement"] == "75").to_numpy()
    vt = val_stock_central["val_totale_eur"].to_numpy()
    vb0 = val_stock_central["val_bati_eur"].to_numpy()

    rows = []
    for label, kh, kc in scenarios:
        k_vec = np.where(is_house, kh, kc)
        vb = k_vec * vb0
        vl = np.maximum(0.05 * vt, vt - vb)

        tot_vl = float(np.sum(vl))
        tot_vt = float(np.sum(vt))
        agg_ls = tot_vl / tot_vt

        ls_paris = float(np.sum(vl[is_paris]) / np.sum(vt[is_paris]))
        ls_d1 = float(np.sum(vl[dec_arr == 1]) / np.sum(vt[dec_arr == 1]))
        ls_d10 = float(np.sum(vl[dec_arr == 10]) / np.sum(vt[dec_arr == 10]))

        rates = _solve_post_cap_rate(target_revenue_eur, tot_vl, eta_mir=eta_mir)
        rows.append(
            {
                "scenario": label,
                "val_totale_md_eur": tot_vt / 1e9,
                "val_foncier_md_eur": tot_vl / 1e9,
                "land_share_pct": 100.0 * agg_ls,
                "paris_land_share_pct": 100.0 * ls_paris,
                "paris_shift_pct": 100.0 * (ls_paris / agg_ls - 1.0),
                "d1_shift_pct": 100.0 * (ls_d1 / agg_ls - 1.0),
                "d10_shift_pct": 100.0 * (ls_d10 / agg_ls - 1.0),
                "tau_lvt_static_pct": rates["tau_static_pct"],
                "tau_lvt_postcap_emp_pct": rates["tau_post_cap_empirical_pct"],
            }
        )
        logger.info(
            "Sensitivity [%s]: BareLand=%.0f Md€ (LS=%.1f%%) | Paris=%+.1f%% | D1=%+.1f%% | D10=%+.1f%%",
            label,
            tot_vl / 1e9,
            100.0 * agg_ls,
            100.0 * (ls_paris / agg_ls - 1.0),
            100.0 * (ls_d1 / agg_ls - 1.0),
            100.0 * (ls_d10 / agg_ls - 1.0),
        )
    return rows


def compare_lvt_vs_real_rei_tfpb(
    val_stock: pl.DataFrame,
    rei_path,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compare pure regional LVT against REAL 2025 municipal Taxe Foncière (DGFiP REI 2025).

    Caveat transparently documented: REI `tfpb_produit_reel_eur` includes both residential and
    commercial/industrial built properties; we therefore compare:
    (a) Effective TFPB rate per municipality (municipal TFPB revenue / total residential wealth), AND
    (b) Statutory communal+EPCI TFPB rate (`tfpb_taux_cumule_pct`, which applies identically to
        residential parcels!) and stylized residential TFPB burden proportional to `base_res * taux`.
    """
    rei = pl.read_parquet(rei_path)

    # Map Paris arrondissements (75101..75120) -> 75056 to match REI municipal code
    stock_com = (
        val_stock.with_columns(
            pl.when(pl.col("code_departement") == "75")
            .then(pl.lit("75056"))
            .otherwise(pl.col("code_commune"))
            .alias("code_commune_rei")
        )
        .group_by("code_commune_rei")
        .agg(
            pl.col("code_departement").first(),
            pl.col("couronne").first(),
            pl.col("bdnb_nb_log_parcelle").sum().alias("n_logements"),
            pl.col("val_totale_eur").sum().alias("val_totale_eur"),
            pl.col("val_foncier_eur").sum().alias("val_foncier_eur"),
            pl.col("filo_rev_moy_ind").median().alias("rev_med_commune"),
            pl.col("x_l93").mean().alias("x_l93"),
            pl.col("y_l93").mean().alias("y_l93"),
            pl.col("p_sol_eur_m2").median().alias("p_sol_med_eur_m2"),
        )
        .with_columns((pl.col("val_foncier_eur") / pl.col("val_totale_eur")).alias("land_share"))
    )

    com = stock_com.join(rei, on="code_commune_rei", how="inner").filter(
        pl.col("tfpb_produit_reel_eur") > 0
    )

    # Regional totals for revenue-neutral comparison against real 2025 TFPB total product
    tot_tfpb_reel = float(com["tfpb_produit_reel_eur"].sum())
    tot_vl = float(com["val_foncier_eur"].sum())
    tot_vt = float(com["val_totale_eur"].sum())

    # Effective real TFPB rate on residential wealth (ratio) & revenue-neutral LVT equivalent
    tau_lvt_eq = tot_tfpb_reel / tot_vl

    com = com.with_columns(
        (pl.col("val_foncier_eur") * tau_lvt_eq).alias("lvt_equiv_eur"),
        (100.0 * pl.col("tfpb_produit_reel_eur") / pl.col("val_totale_eur")).alias("tfpb_eff_rate_on_vt_pct"),
        (pl.col("tfpb_produit_reel_eur") / pl.col("n_logements")).alias("tfpb_reel_par_log"),
        (pl.col("val_foncier_eur") * tau_lvt_eq / pl.col("n_logements")).alias("lvt_equiv_par_log"),
    ).with_columns(
        (100.0 * (pl.col("lvt_equiv_eur") / pl.col("tfpb_produit_reel_eur") - 1.0)).alias("shift_lvt_vs_rei_pct")
    )

    # Aggregate by department
    dep_order = ["75", "92", "93", "94", "78", "91", "95", "77"]
    by_dep = []
    for dep in dep_order:
        s = com.filter(pl.col("code_departement") == dep)
        tf_d = float(s["tfpb_produit_reel_eur"].sum())
        lvt_d = float(s["lvt_equiv_eur"].sum())
        vt_d = float(s["val_totale_eur"].sum())
        n_l = float(s["n_logements"].sum())
        # Dwelling-weighted mean statutory TFPB rate (%)
        w_taux = float(np.average(s["tfpb_taux_cumule_pct"].to_numpy(), weights=s["n_logements"].to_numpy()))
        by_dep.append(
            {
                "dep": dep,
                "n_communes": int(s.height),
                "taux_vote_tfpb_moy_pct": w_taux,
                "tfpb_reel_2025_md_eur": tf_d / 1e9,
                "tfpb_eff_pct_vt": 100.0 * tf_d / vt_d,
                "lvt_equiv_md_eur": lvt_d / 1e9,
                "tfpb_par_log_eur": tf_d / n_l,
                "lvt_par_log_eur": lvt_d / n_l,
                "shift_lvt_vs_rei_pct": 100.0 * (lvt_d / tf_d - 1.0),
            }
        )

    summary = {
        "n_communes_matched": int(com.height),
        "total_tfpb_reel_2025_md_eur": tot_tfpb_reel / 1e9,
        "total_res_wealth_md_eur": tot_vt / 1e9,
        "total_bare_land_md_eur": tot_vl / 1e9,
        "implied_regional_lvt_rate_for_full_tfpb_pct": 100.0 * tau_lvt_eq,
        "by_dep": by_dep,
    }
    logger.info(
        "REI 2025 Comparison (%d communes): Real TFPB 2025 = %.2f Md€ | Paris shift vs real TFPB = %+.1f%% | Dep 93 = %+.1f%% | Dep 77 = %+.1f%%",
        com.height,
        tot_tfpb_reel / 1e9,
        by_dep[0]["shift_lvt_vs_rei_pct"],
        by_dep[2]["shift_lvt_vs_rei_pct"],
        by_dep[7]["shift_lvt_vs_rei_pct"],
    )
    return com, summary
