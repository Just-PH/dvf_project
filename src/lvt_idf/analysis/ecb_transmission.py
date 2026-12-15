"""ECB Monetary Rate Transmission to Bare Land Values & Implied LVT Capitalization.

Analyzes the quarterly bare-land price index extracted from M3 Joint (`2014-Q1` -> `2026-Q2`)
against ECB policy rates (DFR), French 10Y OAT, French new mortgage rates (MIR), and INSEE BT01:
1. Estimates semi-elasticities `d log(p_L) / d r` (in YoY differences & levels with HAC Newey-West SE)
   for pure bare land vs total house prices vs BT01 construction costs.
2. Tests heterogeneous rate transmission across IDF rings (Petite vs Grande Couronne).
3. Translates the empirical rate semi-elasticity into implied LVT capitalization effects
   (how much market land value falls after a 0.5%, 1.0%, 2.0% annual LVT, and net fiscal base).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def analyze_ecb_transmission(
    q_land_idx: pl.DataFrame,
    panel_houses: pl.DataFrame,
    ecb_monthly: pl.DataFrame,
    costs_monthly: pl.DataFrame,
    m3_named_coefs: dict[str, float],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Link quarterly bare-land index, house-price index, BT01, and ECB/mortgage rates."""
    # Aggregate ECB rates & BT01 to quarterly
    q_rates = (
        ecb_monthly.with_columns(
            (pl.col("annee").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre").cast(pl.Utf8)).alias("quarter")
        )
        .group_by("quarter")
        .agg(
            pl.col("annee").first(),
            pl.col("trimestre").first(),
            pl.col("ecb_dfr").mean(),
            pl.col("ecb_dfr_lag4m").mean(),
            pl.col("fr_mortgage_rate").mean(),
            pl.col("fr_mortgage_lag4m").mean(),
            pl.col("fr_oat_10y").mean(),
            pl.col("fr_oat10y_lag4m").mean(),
        )
        .sort("quarter")
    )

    q_bt01 = (
        costs_monthly.with_columns(
            (pl.col("annee").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre").cast(pl.Utf8)).alias("quarter")
        )
        .group_by("quarter")
        .agg(pl.col("bt01_idx_2020").mean().alias("bt01_idx_2020"))
        .with_columns((100.0 * pl.col("bt01_idx_2020")).alias("bt01_base100"))
    )

    # Quarterly median total house €/m² (simple benchmark normalized to 2020Q1 = 100)
    q_house = (
        panel_houses.with_columns(
            (pl.col("annee").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre").cast(pl.Utf8)).alias("quarter")
        )
        .group_by("quarter")
        .agg(
            pl.col("prix_m2_bati").median().alias("house_med_m2"),
            pl.len().alias("n_houses_q"),
        )
        .sort("quarter")
    )
    h_2020q1 = float(q_house.filter(pl.col("quarter") == "2020Q1")["house_med_m2"][0])
    q_house = q_house.with_columns((100.0 * pl.col("house_med_m2") / h_2020q1).alias("house_idx_2020q1"))

    ts = (
        q_land_idx.join(q_house, on="quarter", how="inner")
        .join(q_rates, on="quarter", how="inner")
        .join(q_bt01, on="quarter", how="inner")
        .sort("quarter")
        .with_columns(
            pl.arange(0, pl.len()).cast(pl.Float64).alias("t_idx"),
            pl.col("land_idx_2020q1").log().alias("log_land"),
            pl.col("house_idx_2020q1").log().alias("log_house"),
            pl.col("bt01_base100").log().alias("log_bt01"),
        )
        .with_columns(
            # 4-quarter (YoY) differences eliminate deterministic time trend & seasonality!
            (pl.col("log_land") - pl.col("log_land").shift(4)).alias("d4_log_land"),
            (pl.col("log_house") - pl.col("log_house").shift(4)).alias("d4_log_house"),
            (pl.col("log_bt01") - pl.col("log_bt01").shift(4)).alias("d4_log_bt01"),
            (pl.col("fr_mortgage_lag4m") - pl.col("fr_mortgage_lag4m").shift(4)).alias("d4_mortgage_lag4m"),
            (pl.col("ecb_dfr_lag4m") - pl.col("ecb_dfr_lag4m").shift(4)).alias("d4_dfr_lag4m"),
            (pl.col("fr_oat10y_lag4m") - pl.col("fr_oat10y_lag4m").shift(4)).alias("d4_oat_lag4m"),
        )
    )

    def _hac_reg(y_col: str, x_col: str, add_trend: bool = False) -> dict[str, float]:
        sub = ts.drop_nulls(subset=[y_col, x_col])
        y = sub[y_col].to_numpy()
        X = (
            sm.add_constant(np.column_stack([sub[x_col].to_numpy(), sub["t_idx"].to_numpy()]))
            if add_trend
            else sm.add_constant(sub[x_col].to_numpy())
        )
        fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        return {
            "semi_elasticity_per_1pp": float(fit.params[1]),
            "se_hac": float(fit.bse[1]),
            "t_stat": float(fit.tvalues[1]),
            "r2": float(fit.rsquared),
            "n_quarters": int(sub.height),
        }

    # Core regressions (YoY differences: exact semi-elasticity per +1 percentage point rate rise!)
    reg_land_mir_yoy = _hac_reg("d4_log_land", "d4_mortgage_lag4m")
    reg_house_mir_yoy = _hac_reg("d4_log_house", "d4_mortgage_lag4m")
    reg_bt01_mir_yoy = _hac_reg("d4_log_bt01", "d4_mortgage_lag4m")
    reg_land_dfr_yoy = _hac_reg("d4_log_land", "d4_dfr_lag4m")
    reg_land_mir_lvl = _hac_reg("log_land", "fr_mortgage_lag4m", add_trend=True)

    # Construct rate-neutralized bare land index (removing estimated mortgage-rate shock relative to 2020Q1)
    eta_mir = reg_land_mir_yoy["semi_elasticity_per_1pp"]
    mir_2020q1 = float(ts.filter(pl.col("quarter") == "2020Q1")["fr_mortgage_lag4m"][0])
    ts = ts.with_columns(
        (
            (pl.col("log_land") - eta_mir * (pl.col("fr_mortgage_lag4m") - mir_2020q1)).exp()
        ).alias("land_idx_rate_neutral")
    )

    # Implied LVT capitalization table under:
    # (a) Empirical semi-elasticity eta_mir (short/medium-run capitalization of +tau_LVT in user cost)
    # (b) Long-run steady-state perpetuity formula V_post / V_pre = r_eff / (r_eff + tau_LVT) with r_eff = 3.5%
    r_eff = 0.035
    lvt_cap_table = []
    for tau_pct in (0.5, 1.0, 1.5, 2.0):
        tau = tau_pct / 100.0
        # Empirical (using abs semi-elasticity if negative)
        emp_drop_pct = 100.0 * (np.exp(min(eta_mir, 0.0) * tau_pct) - 1.0)
        # Perpetuity benchmark (r_eff = 3.5%)
        perp_drop_pct = 100.0 * (r_eff / (r_eff + tau) - 1.0)
        lvt_cap_table.append(
            {
                "lvt_rate_pct": tau_pct,
                "empirical_vl_change_pct": float(emp_drop_pct),
                "perpetuity_vl_change_pct": float(perp_drop_pct),
                "empirical_net_tax_base_share": float(1.0 + emp_drop_pct / 100.0),
                "perpetuity_net_tax_base_share": float(1.0 + perp_drop_pct / 100.0),
            }
        )

    summary = {
        "yoy_land_on_mortgage_lag4m": reg_land_mir_yoy,
        "yoy_house_on_mortgage_lag4m": reg_house_mir_yoy,
        "yoy_bt01_on_mortgage_lag4m": reg_bt01_mir_yoy,
        "yoy_land_on_ecb_dfr_lag4m": reg_land_dfr_yoy,
        "level_land_on_mortgage_lag4m_trend": reg_land_mir_lvl,
        "spatial_rate_interactions_m3": {
            "rate_x_petite_couronne": m3_named_coefs.get("rate_x_petite_couronne"),
            "rate_x_log_dist_cbd": m3_named_coefs.get("rate_x_log_dist_cbd"),
        },
        "lvt_capitalization": lvt_cap_table,
    }
    logger.info(
        "ECB Transmission (YoY): Bare Land d(log p_L)/d(MIR) = %+.3f (±%.3f) vs Houses = %+.3f | DFR = %+.3f",
        reg_land_mir_yoy["semi_elasticity_per_1pp"],
        reg_land_mir_yoy["se_hac"],
        reg_house_mir_yoy["semi_elasticity_per_1pp"],
        reg_land_dfr_yoy["semi_elasticity_per_1pp"],
    )
    return ts, summary
