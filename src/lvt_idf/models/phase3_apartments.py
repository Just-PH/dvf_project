"""Phase 3 Pillar 2: Apartment / Paris Bare Land Model (1.18M sales) & Maison-Appart Continuity Test.

Extends bare land valuation to multi-family buildings (`appartement_simple`, including all
369,849 Paris transactions) via BDNB building geometry:
1. Empirically calibrates the habitable-to-gross floor-area ratio (`alpha_hab`) against
   observed `dpe_surface_hab_immeuble` by ring (Paris / Petite Couronne / Grande Couronne).
2. Fits an additive structural Builder's Model on apartments (estimating collective construction
   cost, Haussmannian/vintage premium, DPE A-G green value, and continuous Lambert-93 charge
   foncière `p_SDP(s, t)` in €/m² habitable), plus residual sensitivity across `c_coll ∈ {2000, 2400, 2800}`.
3. Converts charge foncière (€/m² habitable) to implied ground land value (€/m² ground):
       p_L_sol = charge_fonciere_m2 * FAR_eff
4. Runs the **Over-Identification Continuity Test** in mixed 1×1 km cells (`n_maison >= 10` &
   `n_appart >= 10`): compares ground land value inferred from apartments vs houses in the exact
   same neighborhoods, quantifying both spatial coherence and the **zoning density multiplier**.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from lvt_idf.models.phase1_baselines import (
    CONSTRUCTION_PERIODS,
    _assign_period_index,
    _build_material_flags,
)
from lvt_idf.models.phase2_joint import M3JointLandModel, MultiScaleSpatialLandDesign

logger = logging.getLogger(__name__)


def calibrate_apartment_far(appts: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, float]]:
    """Empirically calibrate building habitable surface & effective FAR using BDNB + DPE."""
    # Compute gross floor volume proxy: emprise * nb_niveau
    df = appts.with_columns(
        (pl.col("bdnb_emprise_totale_m2") * pl.col("bdnb_nb_niveau").clip(1.0, 35.0)).alias("_gross_floor_m2")
    )

    # Calibrate median ratio `dpe_surface_hab_immeuble / _gross_floor_m2` per ring
    alpha_by_ring: dict[str, float] = {}
    for ring in ("paris", "petite_couronne", "grande_couronne"):
        sub = df.filter(
            (pl.col("couronne") == ring)
            & pl.col("dpe_surface_hab_immeuble").is_not_null()
            & (pl.col("dpe_surface_hab_immeuble") >= 100.0)
            & pl.col("_gross_floor_m2").is_not_null()
            & (pl.col("_gross_floor_m2") >= 100.0)
        ).with_columns((pl.col("dpe_surface_hab_immeuble") / pl.col("_gross_floor_m2")).alias("_ratio"))
        sub = sub.filter((pl.col("_ratio") >= 0.25) & (pl.col("_ratio") <= 1.25))
        alpha_by_ring[ring] = float(sub["_ratio"].median()) if sub.height > 100 else 0.72

    logger.info("Calibrated habitable/gross floor ratio by ring: %s", {k: round(v, 3) for k, v in alpha_by_ring.items()})

    # Build clean effective habitable area of building (`sdp_hab_immeuble`) & effective FAR (`far_eff`)
    alpha_expr = (
        pl.when(pl.col("couronne") == "paris")
        .then(pl.lit(alpha_by_ring["paris"]))
        .when(pl.col("couronne") == "petite_couronne")
        .then(pl.lit(alpha_by_ring["petite_couronne"]))
        .otherwise(pl.lit(alpha_by_ring["grande_couronne"]))
    )
    df = df.with_columns(
        pl.when(
            pl.col("dpe_surface_hab_immeuble").is_not_null()
            & (pl.col("dpe_surface_hab_immeuble") >= 100.0)
            & (pl.col("dpe_surface_hab_immeuble") <= 50000.0)
        )
        .then(pl.col("dpe_surface_hab_immeuble"))
        .when(pl.col("_gross_floor_m2").is_not_null() & (pl.col("_gross_floor_m2") >= 50.0))
        .then(alpha_expr * pl.col("_gross_floor_m2"))
        .otherwise(None)
        .alias("sdp_hab_immeuble")
    ).with_columns(
        pl.when(
            pl.col("sdp_hab_immeuble").is_not_null()
            & pl.col("surface_cadastrale").is_not_null()
            & (pl.col("surface_cadastrale") >= 30.0)
        )
        .then((pl.col("sdp_hab_immeuble") / pl.col("surface_cadastrale")).clip(0.25, 8.0))
        .otherwise(None)
        .alias("far_eff")
    ).drop("_gross_floor_m2")

    return df, alpha_by_ring


class ApartmentBuilderModel:
    """Additive Structural Builder's Model for Multi-Family Apartments (Charge Foncière + Structure).

    For apartment i of habitable area S_i sold at unit price p_i = P_i / S_i (€/m² habitable):
        p_i = exp(Phi_land_i @ alpha)                                    [Charge foncière €/m² hab]
              + exp(log_c_coll) * BT01_i * exp(X_bati_i @ beta)          [Structure cost €/m² hab]

    Implied ground land value per m² of parcel = Charge foncière (€/m² hab) * FAR_eff.
    """

    def __init__(
        self,
        anchor_c_coll_2020: float | None = 2400.0,
        n_knots_macro: int = 80,
        n_knots_local: int = 280,
        lam_macro: float = 1e-4,
        lam_local: float = 3e-4,
        lam_other: float = 1e-5,
        lam_beta: float = 1e-4,
        maxiter: int = 220,
        c_bounds: tuple[float, float] = (1200.0, 4500.0),
    ) -> None:
        self.anchor_c_coll_2020 = anchor_c_coll_2020
        self.c_bounds = c_bounds
        self.opt_result_: Any = None
        self.lam_macro = lam_macro
        self.lam_local = lam_local
        self.lam_other = lam_other
        self.lam_beta = lam_beta
        self.maxiter = maxiter
        self.land_design = MultiScaleSpatialLandDesign(
            n_knots_macro=n_knots_macro,
            n_knots_local=n_knots_local,
        )
        self.bati_col_names_: list[str] | None = None
        self.bati_cont_stats_: dict[str, tuple[float, float]] | None = None
        self.alpha_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.c_coll_2020_est_: float = 2400.0

    def _build_bati_matrix(self, df: pl.DataFrame, fit_stats: bool = False) -> np.ndarray:
        sb = np.maximum(df["surface_bati_appartement"].to_numpy(), 9.0)
        pieces = np.maximum(df["nb_pieces"].to_numpy().astype(float), 1.0)
        raw_cont = {
            "log_sb_rel": np.log(sb / 55.0),
            "surf_par_piece": sb / pieces,
            "log_nb_niveau": np.log1p(np.maximum(df["bdnb_nb_niveau"].to_numpy(), 0.0)),
        }
        if fit_stats:
            self.bati_cont_stats_ = {}
            for k, v in raw_cont.items():
                med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
                filled = np.where(np.isfinite(v), v, med)
                sd = float(np.std(filled))
                self.bati_cont_stats_[k] = (med, sd if sd > 1e-8 else 1.0)

        assert self.bati_cont_stats_ is not None
        cols: list[np.ndarray] = []
        names: list[str] = []
        for k, (med, sd) in self.bati_cont_stats_.items():
            v = raw_cont[k]
            filled = np.where(np.isfinite(v), v, med)
            cols.append((filled - med) / sd)
            names.append(k)

        cols.append(df["has_dependance"].fill_null(False).cast(pl.Float64).to_numpy())
        names.append("has_dependance")

        # Construction period (ref = 1990_2004)
        p_idx = _assign_period_index(df["annee_construction_best"].to_numpy())
        ref_idx = next(k for k, (nm, _, _) in enumerate(CONSTRUCTION_PERIODS) if nm == "1990_2004")
        for k, (nm, _, _) in enumerate(CONSTRUCTION_PERIODS):
            if k == ref_idx:
                continue
            cols.append((p_idx == k).astype(np.float64))
            names.append(f"period_{nm}")
        cols.append((p_idx == -1).astype(pl.Float64))
        names.append("period_missing")

        mats = _build_material_flags(df)
        for mk, mv in mats.items():
            cols.append(mv)
            names.append(mk)

        cols.append(df["bdnb_bati_patrimonial"].fill_null(False).cast(pl.Float64).to_numpy())
        names.append("bati_patrimonial")

        dpe_arr = df["dpe_classe_clean"].fill_null("MISSING").to_numpy()
        for lvl in ["A", "B", "C", "E", "F", "G", "MISSING"]:
            cols.append((dpe_arr == lvl).astype(np.float64))
            names.append(f"dpe_{lvl}")

        if fit_stats:
            self.bati_col_names_ = names
        return np.column_stack(cols).astype(np.float64)

    def fit(self, df_appts: pl.DataFrame, max_train_rows: int = 350_000) -> ApartmentBuilderModel:
        # Subsample deterministically if >350k rows so L-BFGS-B runs in <45s on Mac CPU
        if df_appts.height > max_train_rows:
            df_tr = df_appts.sample(n=max_train_rows, seed=42)
        else:
            df_tr = df_appts

        self.land_design.fit(df_tr)
        X_l = self.land_design.transform(df_tr)
        X_b = self._build_bati_matrix(df_tr, fit_stats=True)

        bt01 = df_tr["bt01_idx_2020"].fill_null(1.0).to_numpy()
        p_m2 = df_tr["prix_m2_bati"].to_numpy()
        log_p_m2 = np.log(p_m2)

        n_obs, p_land = X_l.shape
        p_bati = X_b.shape[1]

        assert self.land_design.spline_macro_mask_ is not None
        assert self.land_design.spline_local_mask_ is not None
        reg_alpha = np.full(p_land, self.lam_other, dtype=np.float64)
        reg_alpha[self.land_design.spline_macro_mask_] = self.lam_macro
        reg_alpha[self.land_design.spline_local_mask_] = self.lam_local
        reg_alpha[0] = 0.0

        init_c = self.anchor_c_coll_2020 if self.anchor_c_coll_2020 is not None else 2400.0
        # Init charge foncière as max(p_m2 - 0.85*init_c*bt01, 0.25*p_m2)
        cf_init = np.maximum(p_m2 - 0.85 * init_c * bt01, 0.25 * p_m2)
        r_init = Ridge(alpha=25.0, fit_intercept=True).fit(X_l[:, 1:], np.log(cf_init))
        alpha0 = np.concatenate([[float(r_init.intercept_)], r_init.coef_])
        beta0 = np.zeros(p_bati, dtype=np.float64)

        free_c = self.anchor_c_coll_2020 is None
        if free_c:
            theta0 = np.concatenate([alpha0, [np.log(init_c)], beta0])
        else:
            log_c_fixed = float(np.log(self.anchor_c_coll_2020))
            theta0 = np.concatenate([alpha0, beta0])

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * p_land
        if free_c:
            bounds.append((np.log(self.c_bounds[0]), np.log(self.c_bounds[1])))
        bounds.extend([(-1.2, 1.2)] * p_bati)

        inv_n = 1.0 / n_obs

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = theta[:p_land]
            if free_c:
                log_c = theta[p_land]
                beta = theta[p_land + 1 :]
            else:
                log_c = log_c_fixed
                beta = theta[p_land:]

            v_cf = np.exp(np.clip(X_l @ alpha, -5.0, 15.0))
            v_b = bt01 * np.exp(np.clip(log_c + X_b @ beta, -5.0, 15.0))
            p_hat = v_cf + v_b
            diff = np.log(p_hat) - log_p_m2

            loss = (
                inv_n * float(np.dot(diff, diff))
                + float(np.dot(reg_alpha * alpha, alpha))
                + self.lam_beta * float(np.dot(beta, beta))
            )

            r = (2.0 * inv_n) * diff
            w_l = v_cf / p_hat
            w_b = v_b / p_hat
            g_alpha = X_l.T @ (r * w_l) + 2.0 * (reg_alpha * alpha)
            g_beta = X_b.T @ (r * w_b) + 2.0 * self.lam_beta * beta
            if free_c:
                g_lc = float(np.sum(r * w_b))
                return loss, np.concatenate([g_alpha, [g_lc], g_beta])
            return loss, np.concatenate([g_alpha, g_beta])

        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )
        th = res.x
        self.opt_result_ = res
        self.alpha_ = th[:p_land].copy()
        if free_c:
            self.c_coll_2020_est_ = float(np.exp(th[p_land]))
            self.beta_ = th[p_land + 1 :].copy()
        else:
            self.c_coll_2020_est_ = float(self.anchor_c_coll_2020)
            self.beta_ = th[p_land:].copy()
        return self

    def predict_charge_fonciere_m2(
        self,
        df: pl.DataFrame,
        override_quarter: str | None = None,
        zero_rate_interaction: bool = False,
    ) -> np.ndarray:
        """Predicted charge foncière (€/m² habitable) for apartments."""
        assert self.alpha_ is not None
        X_l = self.land_design.transform(
            df,
            override_quarter=override_quarter,
            zero_rate_interaction=zero_rate_interaction,
        )
        return np.exp(X_l @ self.alpha_)

    def predict_structure_m2(self, df: pl.DataFrame) -> np.ndarray:
        assert self.beta_ is not None
        X_b = self._build_bati_matrix(df, fit_stats=False)
        bt01 = df["bt01_idx_2020"].fill_null(1.0).to_numpy()
        return self.c_coll_2020_est_ * bt01 * np.exp(X_b @ self.beta_)

    def predict_total_m2(self, df: pl.DataFrame) -> np.ndarray:
        return self.predict_charge_fonciere_m2(df) + self.predict_structure_m2(df)

    def building_coefficients(self) -> dict[str, float]:
        assert self.beta_ is not None and self.bati_col_names_ is not None
        return dict(zip(self.bati_col_names_, [float(v) for v in self.beta_]))


def run_maison_appart_continuity_test(
    houses: pl.DataFrame,
    appts: pl.DataFrame,
    m3_houses: M3JointLandModel,
    m_appts: ApartmentBuilderModel,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Over-identification continuity test across mixed 1×1 km cells (Maisons vs Appartements).

    Computes for every mixed 1×1 km cell (n_maison >= 10 and n_appart >= 10) at normalized
    reference date 2020Q1 (rate-neutralized):
    - `p_sol_maison`: €/m² ground land price from houses/TAB (M3)
    - `p_sol_appart`: €/m² ground land price from apartments (`charge_fonciere_m2 * FAR_eff`)
    - `far_maison`, `far_appart`: effective FAR in each segment
    - Measures log-correlation and the density-elasticity linking collective vs single-family ground value.
    """
    # Predict rate-neutralized 2020Q1 land values per m² of ground
    p_sol_h = m3_houses.predict_unit_land_price_ref500(
        houses, override_quarter="2020Q1", zero_rate_interaction=True
    )
    far_h = (houses["surface_bati_maison"] / houses["surface_terrain_dvf"]).clip(0.05, 2.5).to_numpy()

    appts_far = appts.filter(pl.col("far_eff").is_not_null())
    cf_a = m_appts.predict_charge_fonciere_m2(
        appts_far, override_quarter="2020Q1", zero_rate_interaction=True
    )
    far_a = appts_far["far_eff"].to_numpy()
    p_sol_a = cf_a * far_a

    cell_h = (
        houses.select("grid_1km_x", "grid_1km_y", "couronne", "dist_cbd_km", "x_l93", "y_l93")
        .with_columns(
            pl.Series("p_sol_h", p_sol_h),
            pl.Series("far_h", far_h),
        )
        .group_by(["grid_1km_x", "grid_1km_y"])
        .agg(
            pl.col("couronne").mode().first().alias("couronne"),
            pl.col("dist_cbd_km").mean().alias("dist_cbd_km"),
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            pl.col("p_sol_h").median().alias("p_sol_maison"),
            pl.col("far_h").median().alias("far_maison"),
            pl.len().alias("n_maison"),
        )
        .filter(pl.col("n_maison") >= 10)
    )

    cell_a = (
        appts_far.select("grid_1km_x", "grid_1km_y")
        .with_columns(
            pl.Series("p_sol_a", p_sol_a),
            pl.Series("cf_a", cf_a),
            pl.Series("far_a", far_a),
        )
        .group_by(["grid_1km_x", "grid_1km_y"])
        .agg(
            pl.col("p_sol_a").median().alias("p_sol_appart"),
            pl.col("cf_a").median().alias("cf_appart_m2"),
            pl.col("far_a").median().alias("far_appart"),
            pl.len().alias("n_appart"),
        )
        .filter(pl.col("n_appart") >= 10)
    )

    mixed = cell_h.join(cell_a, on=["grid_1km_x", "grid_1km_y"], how="inner").with_columns(
        (pl.col("p_sol_appart") / pl.col("p_sol_maison")).alias("ratio_p_sol_a_vs_m"),
        (pl.col("far_appart") / pl.col("far_maison")).alias("ratio_far_a_vs_m"),
        (pl.col("p_sol_appart").log()).alias("log_p_sol_a"),
        (pl.col("p_sol_maison").log()).alias("log_p_sol_m"),
        (pl.col("far_appart") / pl.col("far_maison")).log().alias("log_ratio_far"),
    )

    # Fit log(p_sol_a / p_sol_m) = a + eta * log(far_a / far_m) to estimate zoning density elasticity eta!
    y_diff = (mixed["log_p_sol_a"] - mixed["log_p_sol_m"]).to_numpy()
    x_far = mixed["log_ratio_far"].to_numpy()
    # Simple OLS
    X_mat = np.column_stack([np.ones(len(x_far)), x_far])
    coef, _, _, _ = np.linalg.lstsq(X_mat, y_diff, rcond=None)
    intercept_a, eta_far = float(coef[0]), float(coef[1])

    # Normalized ground value after removing the empirical density premium FAR^eta
    p_sol_a_adj = mixed["p_sol_appart"].to_numpy() / (mixed["ratio_far_a_vs_m"].to_numpy() ** eta_far)
    mixed = mixed.with_columns(pl.Series("p_sol_appart_far_adj", p_sol_a_adj))

    corr_raw = float(np.corrcoef(mixed["log_p_sol_m"].to_numpy(), mixed["log_p_sol_a"].to_numpy())[0, 1])
    corr_adj = float(np.corrcoef(mixed["log_p_sol_m"].to_numpy(), np.log(p_sol_a_adj))[0, 1])

    # Ring breakdown
    by_ring = {}
    for ring in ("paris", "petite_couronne", "grande_couronne"):
        s = mixed.filter(pl.col("couronne") == ring)
        if s.height < 5:
            continue
        by_ring[ring] = {
            "n_cells": int(s.height),
            "med_p_sol_maison": float(s["p_sol_maison"].median()),
            "med_p_sol_appart": float(s["p_sol_appart"].median()),
            "med_cf_appart": float(s["cf_appart_m2"].median()),
            "med_far_maison": float(s["far_maison"].median()),
            "med_far_appart": float(s["far_appart"].median()),
            "med_ratio_p_sol": float(s["ratio_p_sol_a_vs_m"].median()),
            "med_ratio_far": float(s["ratio_far_a_vs_m"].median()),
            "med_ratio_after_far_adj": float((s["p_sol_appart_far_adj"] / s["p_sol_maison"]).median()),
        }

    summary = {
        "n_mixed_cells_1km": int(mixed.height),
        "log_corr_raw": corr_raw,
        "log_corr_far_adj": corr_adj,
        "zoning_density_elasticity_eta": eta_far,
        "residual_log_intercept": intercept_a,
        "med_ratio_p_sol_all": float(mixed["ratio_p_sol_a_vs_m"].median()),
        "med_ratio_far_all": float(mixed["ratio_far_a_vs_m"].median()),
        "med_ratio_after_far_adj_all": float((mixed["p_sol_appart_far_adj"] / mixed["p_sol_maison"]).median()),
        "by_ring": by_ring,
    }
    logger.info(
        "Continuity Test (%d mixed 1km cells): corr(log p_sol)=%.3f | med(p_a/p_m)=%.2fx vs med(FAR_a/FAR_m)=%.2fx | eta_FAR=%.2f | post-adj ratio=%.2f",
        mixed.height,
        corr_raw,
        summary["med_ratio_p_sol_all"],
        summary["med_ratio_far_all"],
        eta_far,
        summary["med_ratio_after_far_adj_all"],
    )
    return mixed, summary
