"""Phase 2 models: Joint Multi-Scale Spatial Field (M3), GBDT Benchmarks (M4), and Spatial Conformal Intervals.

Key upgrades over Phase 1:
1. Two-scale Gaussian RBF spatial field (macro + fine local knots) in Lambert-93 without
   socioeconomic Filosofi covariates (eliminating the spatial-sorting distortion found in Phase 1).
2. Quarterly time fixed effects (2014-Q1 -> 2026-Q2) + explicit spatial interaction with lagged
   French mortgage / ECB rates (`fr_mortgage_lag4m_c2020 * ring/dist_cbd`).
3. Piecewise-linear lot-size spline (knots at 250, 500, 1000, 2500 m²) capturing concave land
   pricing, with optional TAB-specific lot-size flexibility.
4. M3 Joint Likelihood coupling Built Houses + Explicit TAB (with optional IPW selection-bias
   reweighting so inner-ring TAB are not drowned out by peripheral TAB).
5. M4 Non-parametric ML benchmarks (`HistGradientBoostingRegressor`: TAB-only vs Joint).
6. Mondrian Spatial Conformal Prediction intervals (80% & 90% coverage on 5 km spatial blocks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from lvt_idf.models.phase1_baselines import (
    REF_LOT_SIZE_M2,
    BuildingFeatureDesign,
    compute_m1_residual_land_values,
)

# Lot-size spline knots in m² (piecewise-linear in log(S / 500))
LOT_SPLINE_KNOTS_M2 = (250.0, 500.0, 1000.0, 2500.0)


def lot_size_spline_basis(surface_terrain: np.ndarray) -> np.ndarray:
    """Piecewise-linear spline basis in log(S / 500) with hinge knots at 250, 500, 1000, 2500 m².

    Column 0 is log(S / 500); columns 1..k are hinge terms max(0, log(S/500) - log(knot/500))
    (or negative hinge for 250 m²), so at S = 500 m² all columns are cleanly anchored.
    """
    log_s = np.log(np.maximum(surface_terrain, 1.0) / REF_LOT_SIZE_M2)
    cols = [log_s]
    for knot in LOT_SPLINE_KNOTS_M2:
        k_log = np.log(knot / REF_LOT_SIZE_M2)
        if knot < REF_LOT_SIZE_M2:
            # Below 500 m² hinge (0 at S >= 500 m²)
            cols.append(np.minimum(0.0, log_s - k_log) - np.minimum(0.0, -k_log))
        elif knot > REF_LOT_SIZE_M2:
            # Above 500 m² hinge (0 at S <= 500 m²)
            cols.append(np.maximum(0.0, log_s - k_log))
        else:
            # Slope change exactly at 500 m²
            cols.append(np.maximum(0.0, log_s))
    return np.column_stack(cols)


def compute_tab_ipw_weights(
    df_houses: pl.DataFrame,
    df_tabs: pl.DataFrame,
    clip_bounds: tuple[float, float] = (0.4, 8.0),
) -> np.ndarray:
    """Estimate stabilized Inverse-Probability Weights (IPW) correcting spatial selection bias of TAB.

    Upweights inner-ring / near-CBD TAB that are underrepresented relative to the spatial
    distribution of built houses, preventing outer Seine-et-Marne TAB from dominating the joint fit.
    """
    def _feats(d: pl.DataFrame) -> np.ndarray:
        dist = np.log1p(np.maximum(d["dist_cbd_km"].to_numpy(), 0.0))
        pc = (d["couronne"] == "petite_couronne").cast(pl.Float64).to_numpy()
        paris = (d["couronne"] == "paris").cast(pl.Float64).to_numpy()
        x = d["x_l93"].to_numpy() / 100_000.0
        y = d["y_l93"].to_numpy() / 100_000.0
        return np.column_stack([dist, dist**2, pc, paris, x, y])

    X_h = _feats(df_houses)
    X_t = _feats(df_tabs)
    X = np.vstack([X_h, X_t])
    y = np.concatenate([np.zeros(len(X_h)), np.ones(len(X_t))])

    clf = LogisticRegression(C=1.0, max_iter=200)
    clf.fit(X, y)
    p_tab = np.clip(clf.predict_proba(X_t)[:, 1], 0.005, 0.995)
    # Odds ratio P(House|s) / P(TAB|s) normalized to mean 1.0
    raw_w = (1.0 - p_tab) / p_tab
    w = raw_w / np.mean(raw_w)
    w = np.clip(w, clip_bounds[0], clip_bounds[1])
    return w / np.mean(w)


@dataclass
class MultiScaleSpatialLandDesign:
    """Two-scale Gaussian RBF Lambert-93 field + quarterly FE + ECB/mortgage rate interactions.

    Deliberately excludes Filosofi socioeconomic proxies (which caused spatial-sorting bias
    on bare land in Phase 1 ablation) while keeping physical/regulatory land fundamentals.
    """

    n_knots_macro: int = 80
    n_knots_local: int = 320
    ref_quarter: str = "2020Q1"
    include_rate_interactions: bool = True
    include_plu: bool = True
    knots_macro_: np.ndarray | None = None
    knots_local_: np.ndarray | None = None
    bw_macro_: float = 0.6
    bw_local_: float = 0.18
    xy_mean_: np.ndarray | None = None
    xy_std_: np.ndarray | None = None
    quarters_: list[str] | None = None
    col_names_: list[str] | None = None
    spline_macro_mask_: np.ndarray | None = None
    spline_local_mask_: np.ndarray | None = None
    cont_stats_: dict[str, tuple[float, float]] | None = None

    @staticmethod
    def _quarter_labels(df: pl.DataFrame) -> np.ndarray:
        return (
            df.select(
                (pl.col("annee").cast(pl.Utf8) + pl.lit("Q") + pl.col("trimestre").cast(pl.Utf8)).alias("q")
            )["q"]
            .to_numpy()
        )

    def fit(self, df: pl.DataFrame) -> MultiScaleSpatialLandDesign:
        xy = np.column_stack([df["x_l93"].to_numpy() / 1000.0, df["y_l93"].to_numpy() / 1000.0])
        self.xy_mean_ = np.nanmean(xy, axis=0)
        self.xy_std_ = np.maximum(np.nanstd(xy, axis=0), 1.0)
        xy_s = (xy - self.xy_mean_) / self.xy_std_

        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(xy_s), size=min(len(xy_s), 80_000), replace=False)
        xy_sample = xy_s[sample_idx]

        # Macro knots
        km_m = MiniBatchKMeans(
            n_clusters=min(self.n_knots_macro, len(xy_sample)),
            random_state=42,
            batch_size=4096,
            n_init=3,
        ).fit(xy_sample)
        self.knots_macro_ = km_m.cluster_centers_
        dm = cdist(self.knots_macro_, self.knots_macro_)
        np.fill_diagonal(dm, np.inf)
        self.bw_macro_ = max(float(np.median(np.min(dm, axis=1))) * 2.2, 0.25)

        # Fine local knots
        km_l = MiniBatchKMeans(
            n_clusters=min(self.n_knots_local, len(xy_sample)),
            random_state=142,
            batch_size=4096,
            n_init=3,
        ).fit(xy_sample)
        self.knots_local_ = km_l.cluster_centers_
        dl = cdist(self.knots_local_, self.knots_local_)
        np.fill_diagonal(dl, np.inf)
        self.bw_local_ = max(float(np.median(np.min(dl, axis=1))) * 1.6, 0.08)

        q_arr = self._quarter_labels(df)
        self.quarters_ = sorted(str(q) for q in np.unique(q_arr) if str(q) != self.ref_quarter)

        self.cont_stats_ = {}
        for name, vals in self._raw_continuous(df).items():
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            filled = np.where(np.isfinite(vals), vals, med)
            std = float(np.std(filled))
            self.cont_stats_[name] = (med, std if std > 1e-8 else 1.0)

        self._build_matrix(df.head(2), record_meta=True)
        return self

    def _raw_continuous(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "log_dist_cbd": np.log1p(np.maximum(df["dist_cbd_km"].to_numpy(), 0.0)),
        }
        if "compacite" in df.columns:
            out["compacite"] = df["compacite"].to_numpy()
        if "dist_rail_heavy_m" in df.columns:
            out["log_dist_rail"] = np.log1p(np.maximum(df["dist_rail_heavy_m"].to_numpy(), 0.0))
        if "dist_metro_m" in df.columns:
            out["log_dist_metro"] = np.log1p(np.maximum(df["dist_metro_m"].to_numpy(), 0.0))
        if "n_rail_1km" in df.columns:
            out["log_n_rail_1km"] = np.log1p(np.maximum(df["n_rail_1km"].to_numpy().astype(float), 0.0))
        return out

    def _build_matrix(
        self,
        df: pl.DataFrame,
        record_meta: bool = False,
        override_quarter: str | None = None,
        zero_rate_interaction: bool = False,
    ) -> np.ndarray:
        assert self.knots_macro_ is not None and self.knots_local_ is not None
        assert self.xy_mean_ is not None and self.xy_std_ is not None
        assert self.quarters_ is not None and self.cont_stats_ is not None

        n = df.height
        xy = np.column_stack([df["x_l93"].to_numpy() / 1000.0, df["y_l93"].to_numpy() / 1000.0])
        xy_s = (xy - self.xy_mean_) / self.xy_std_

        cols: list[np.ndarray] = [np.ones(n), xy_s[:, 0], xy_s[:, 1]]
        names: list[str] = ["intercept", "x_std", "y_std"]
        is_macro: list[bool] = [False, False, False]
        is_local: list[bool] = [False, False, False]

        # Macro RBF basis
        d2_m = cdist(xy_s, self.knots_macro_, metric="sqeuclidean")
        cols.append(np.exp(-0.5 * d2_m / (self.bw_macro_**2)))
        nm = self.knots_macro_.shape[0]
        names.extend([f"rbf_m_{k}" for k in range(nm)])
        is_macro.extend([True] * nm)
        is_local.extend([False] * nm)

        # Fine local RBF basis
        d2_l = cdist(xy_s, self.knots_local_, metric="sqeuclidean")
        cols.append(np.exp(-0.5 * d2_l / (self.bw_local_**2)))
        nl = self.knots_local_.shape[0]
        names.extend([f"rbf_l_{k}" for k in range(nl)])
        is_macro.extend([False] * nl)
        is_local.extend([True] * nl)

        # Quarterly time fixed effects (ref = 2020Q1)
        q_arr = np.full(n, override_quarter) if override_quarter is not None else self._quarter_labels(df)
        for q in self.quarters_:
            cols.append((q_arr == q).astype(np.float64))
            names.append(f"q_{q}")
            is_macro.append(False)
            is_local.append(False)

        # Continuous physical & rail accessibility controls
        raw_cont = self._raw_continuous(df)
        std_cont: dict[str, np.ndarray] = {}
        for name, (med, std) in self.cont_stats_.items():
            vals = raw_cont[name]
            filled = np.where(np.isfinite(vals), vals, med)
            z_val = (filled - med) / std
            std_cont[name] = z_val
            cols.append(z_val)
            names.append(name)
            is_macro.append(False)
            is_local.append(False)

        # Heterogeneous ECB / mortgage rate spatial interactions
        if self.include_rate_interactions and "fr_mortgage_lag4m_c2020" in df.columns:
            rate_c = (
                np.zeros(n, dtype=np.float64)
                if zero_rate_interaction
                else df["fr_mortgage_lag4m_c2020"].fill_null(0.0).to_numpy()
            )
            is_pc = (df["couronne"].fill_null("") == "petite_couronne").cast(pl.Float64).to_numpy()
            cols.append(rate_c * is_pc)
            names.append("rate_x_petite_couronne")
            is_macro.append(False)
            is_local.append(False)

            cols.append(rate_c * std_cont["log_dist_cbd"])
            names.append("rate_x_log_dist_cbd")
            is_macro.append(False)
            is_local.append(False)

        # PLU zoning fixed effects (ref = U)
        if self.include_plu and "plu_typezone" in df.columns:
            plu_arr = df["plu_typezone"].fill_null("MISSING").to_numpy()
            for z in ["AUc", "AUs", "A", "N", "MISSING"]:
                cols.append((plu_arr == z).astype(np.float64))
                names.append(f"plu_{z}")
                is_macro.append(False)
                is_local.append(False)

        if "is_mono_parcelle" in df.columns:
            cols.append((~df["is_mono_parcelle"].fill_null(True).to_numpy()).astype(np.float64))
            names.append("is_multi_parcelle")
            is_macro.append(False)
            is_local.append(False)

        X = np.column_stack(cols)
        if record_meta:
            self.col_names_ = names
            self.spline_macro_mask_ = np.array(is_macro, dtype=bool)
            self.spline_local_mask_ = np.array(is_local, dtype=bool)
        return X

    def transform(
        self,
        df: pl.DataFrame,
        override_quarter: str | None = None,
        zero_rate_interaction: bool = False,
    ) -> np.ndarray:
        return self._build_matrix(
            df,
            record_meta=False,
            override_quarter=override_quarter,
            zero_rate_interaction=zero_rate_interaction,
        )


class M3JointLandModel:
    """Joint Structural Land-Structure Model (Built Houses + Explicit TAB + optional BT01 cost prior).

    Houses i in H:  P_i = exp(Phi_land_i @ alpha + B_lot(S_i) @ gamma_H)
                          + exp(log_cS) * BT01_i * S_bati_i * exp(X_bati_i @ beta)
    TAB j in T:     P_j = exp(Phi_land_j @ alpha + B_lot(S_j) @ gamma_T + delta_tab)

    Notes on `delta_tab` and `gamma_T`:
    - When `allow_tab_shift=False` (strict structural identification), bare land and built-plot
      underlying land follow the exact same price level (`delta_tab = 0`).
    - When `allow_tab_shift=True`, `delta_tab` explicitly measures any systematic premium/discount
      of serviced bare land (e.g., viabilisation / development-ready premium vs occupied parcel).
    - Separate lot-size splines `gamma_T` vs `gamma_H` capture the fact that excess garden land on
      an existing house scales differently than a buildable TAB parcel.
    """

    def __init__(
        self,
        w_tab: float = 0.50,
        reweight_tab_ipw: bool = True,
        prior_c_2020: float | None = 1800.0,
        lam_prior_c: float = 0.02,
        allow_tab_shift: bool = False,
        n_knots_macro: int = 80,
        n_knots_local: int = 320,
        lam_macro: float = 1e-4,
        lam_local: float = 3e-4,
        lam_other: float = 1e-5,
        lam_beta: float = 1e-4,
        lam_gamma_diff: float = 1e-3,
        maxiter: int = 300,
    ) -> None:
        self.w_tab = w_tab
        self.reweight_tab_ipw = reweight_tab_ipw
        self.prior_c_2020 = prior_c_2020
        self.lam_prior_c = lam_prior_c
        self.allow_tab_shift = allow_tab_shift
        self.lam_macro = lam_macro
        self.lam_local = lam_local
        self.lam_other = lam_other
        self.lam_beta = lam_beta
        self.lam_gamma_diff = lam_gamma_diff
        self.maxiter = maxiter

        self.land_design = MultiScaleSpatialLandDesign(
            n_knots_macro=n_knots_macro,
            n_knots_local=n_knots_local,
        )
        self.bati_design = BuildingFeatureDesign(include_bdnb=True, include_dpe=True)

        self.alpha_: np.ndarray | None = None
        self.gamma_h_: np.ndarray | None = None
        self.gamma_t_: np.ndarray | None = None
        self.delta_tab_: float = 0.0
        self.c_2020_est_: float = 1800.0
        self.beta_: np.ndarray | None = None
        self.opt_result_: Any = None

    def fit(self, df_houses: pl.DataFrame, df_tabs: pl.DataFrame) -> M3JointLandModel:
        # Fit spatial knots on combined House + TAB geography
        combined_geo = pl.concat(
            [
                df_houses.select(
                    "x_l93",
                    "y_l93",
                    "dist_cbd_km",
                    "annee",
                    "trimestre",
                    "couronne",
                    *[c for c in ["compacite", "dist_rail_heavy_m", "dist_metro_m", "n_rail_1km", "plu_typezone", "is_mono_parcelle", "fr_mortgage_lag4m_c2020"] if c in df_houses.columns],
                ),
                df_tabs.select(
                    "x_l93",
                    "y_l93",
                    "dist_cbd_km",
                    "annee",
                    "trimestre",
                    "couronne",
                    *[c for c in ["compacite", "dist_rail_heavy_m", "dist_metro_m", "n_rail_1km", "plu_typezone", "is_mono_parcelle", "fr_mortgage_lag4m_c2020"] if c in df_tabs.columns],
                ),
            ],
            how="vertical",
        )
        self.land_design.fit(combined_geo)
        self.bati_design.fit(df_houses)

        X_lh = self.land_design.transform(df_houses)
        X_lt = self.land_design.transform(df_tabs)
        X_bh = self.bati_design.transform(df_houses)

        B_lot_h = lot_size_spline_basis(df_houses["surface_terrain_dvf"].to_numpy())
        B_lot_t = lot_size_spline_basis(df_tabs["surface_terrain_dvf"].to_numpy())

        sb_bt01 = df_houses["surface_bati_maison"].to_numpy() * df_houses["bt01_idx_2020"].fill_null(1.0).to_numpy()
        log_p_h = np.log(df_houses["valeur_fonciere"].to_numpy())
        log_p_t = np.log(df_tabs["valeur_fonciere"].to_numpy())

        if self.reweight_tab_ipw and df_tabs.height >= 50:
            w_t_obs = compute_tab_ipw_weights(df_houses, df_tabs)
        else:
            w_t_obs = np.ones(df_tabs.height, dtype=np.float64)

        n_h, p_land = X_lh.shape
        p_lot = B_lot_h.shape[1]
        p_bati = X_bh.shape[1]

        # Regularization vector on alpha
        assert self.land_design.spline_macro_mask_ is not None
        assert self.land_design.spline_local_mask_ is not None
        reg_alpha = np.full(p_land, self.lam_other, dtype=np.float64)
        reg_alpha[self.land_design.spline_macro_mask_] = self.lam_macro
        reg_alpha[self.land_design.spline_local_mask_] = self.lam_local
        reg_alpha[0] = 0.0

        # Smart initialization: Ridge on TAB + residual houses
        init_c = self.prior_c_2020 if self.prior_c_2020 is not None else 1800.0
        vl_init, _ = compute_m1_residual_land_values(df_houses, c_2020=init_c, depreciation_mode="linear_age")
        vl_clip = np.maximum(vl_init, 0.15 * df_houses["valeur_fonciere"].to_numpy())
        X_init = np.vstack([np.column_stack([X_lh[:, 1:], B_lot_h]), np.column_stack([X_lt[:, 1:], B_lot_t])])
        y_init = np.concatenate([np.log(vl_clip), log_p_t])
        r_init = Ridge(alpha=25.0, fit_intercept=True).fit(X_init, y_init)
        alpha0 = np.concatenate([[float(r_init.intercept_)], r_init.coef_[: p_land - 1]])
        gamma0 = r_init.coef_[p_land - 1 :].copy()
        beta0 = np.zeros(p_bati, dtype=np.float64)

        # Parameter layout: [alpha (p_land), gamma_h (p_lot), gamma_t (p_lot), log_c (1), beta (p_bati), (opt delta_tab)]
        parts = [alpha0, gamma0, gamma0.copy(), np.array([np.log(init_c)]), beta0]
        if self.allow_tab_shift:
            parts.append(np.array([0.0]))
        theta0 = np.concatenate(parts)

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * p_land
        bounds.extend([(-1.0, 1.5)] * p_lot)  # gamma_h
        bounds.extend([(-1.0, 1.5)] * p_lot)  # gamma_t
        bounds.append((np.log(600.0), np.log(4000.0)))  # log_c
        bounds.extend([(-1.5, 1.5)] * p_bati)  # beta
        if self.allow_tab_shift:
            bounds.append((-0.8, 0.8))

        w_h_scale = (1.0 - self.w_tab) / max(n_h, 1)
        w_t_scale = self.w_tab / max(float(np.sum(w_t_obs)), 1.0)
        log_c0 = float(np.log(init_c))
        use_prior = self.prior_c_2020 is not None and self.lam_prior_c > 0.0

        idx_gh = p_land
        idx_gt = idx_gh + p_lot
        idx_lc = idx_gt + p_lot
        idx_b = idx_lc + 1
        idx_dt = idx_b + p_bati

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = theta[:p_land]
            gamma_h = theta[idx_gh:idx_gt]
            gamma_t = theta[idx_gt:idx_lc]
            log_c = theta[idx_lc]
            beta = theta[idx_b:idx_dt]
            delta_tab = theta[idx_dt] if self.allow_tab_shift else 0.0

            # House forward pass
            eta_lh = np.clip(X_lh @ alpha + B_lot_h @ gamma_h, -10.0, 25.0)
            eta_bh = np.clip(log_c + X_bh @ beta, -5.0, 15.0)
            v_lh = np.exp(eta_lh)
            v_bh = sb_bt01 * np.exp(eta_bh)
            p_hat_h = v_lh + v_bh
            diff_h = np.log(p_hat_h) - log_p_h

            # TAB forward pass
            eta_lt = np.clip(X_lt @ alpha + B_lot_t @ gamma_t + delta_tab, -10.0, 25.0)
            diff_t = eta_lt - log_p_t

            # Total loss
            loss_h = w_h_scale * float(np.dot(diff_h, diff_h))
            loss_t = w_t_scale * float(np.dot(w_t_obs * diff_t, diff_t))
            gdiff = gamma_h - gamma_t
            reg = (
                float(np.dot(reg_alpha * alpha, alpha))
                + self.lam_beta * float(np.dot(beta, beta))
                + self.lam_gamma_diff * float(np.dot(gdiff, gdiff))
            )
            if use_prior:
                reg += self.lam_prior_c * float((log_c - log_c0) ** 2)
            loss = loss_h + loss_t + reg

            # Analytical gradients
            r_h = (2.0 * w_h_scale) * diff_h
            w_lh = v_lh / p_hat_h
            w_bh = v_bh / p_hat_h
            rw_lh = r_h * w_lh
            rw_bh = r_h * w_bh

            r_t = (2.0 * w_t_scale) * (w_t_obs * diff_t)

            g_alpha = (X_lh.T @ rw_lh) + (X_lt.T @ r_t) + 2.0 * (reg_alpha * alpha)
            g_gh = (B_lot_h.T @ rw_lh) + 2.0 * self.lam_gamma_diff * gdiff
            g_gt = (B_lot_t.T @ r_t) - 2.0 * self.lam_gamma_diff * gdiff
            g_lc = float(np.sum(rw_bh)) + (2.0 * self.lam_prior_c * (log_c - log_c0) if use_prior else 0.0)
            g_b = (X_bh.T @ rw_bh) + 2.0 * self.lam_beta * beta

            g_parts = [g_alpha, g_gh, g_gt, np.array([g_lc]), g_b]
            if self.allow_tab_shift:
                g_parts.append(np.array([float(np.sum(r_t))]))
            return loss, np.concatenate(g_parts)

        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )
        self.opt_result_ = res
        th = res.x
        self.alpha_ = th[:p_land].copy()
        self.gamma_h_ = th[idx_gh:idx_gt].copy()
        self.gamma_t_ = th[idx_gt:idx_lc].copy()
        self.c_2020_est_ = float(np.exp(th[idx_lc]))
        self.beta_ = th[idx_b:idx_dt].copy()
        self.delta_tab_ = float(th[idx_dt]) if self.allow_tab_shift else 0.0
        return self

    def predict_land_value(self, df: pl.DataFrame, as_tab: bool = True) -> np.ndarray:
        assert self.alpha_ is not None and self.gamma_h_ is not None and self.gamma_t_ is not None
        X_l = self.land_design.transform(df)
        B_lot = lot_size_spline_basis(df["surface_terrain_dvf"].to_numpy())
        gamma = self.gamma_t_ if as_tab else self.gamma_h_
        shift = self.delta_tab_ if as_tab else 0.0
        return np.exp(X_l @ self.alpha_ + B_lot @ gamma + shift)

    def predict_unit_land_price_ref500(
        self,
        df: pl.DataFrame,
        override_quarter: str | None = None,
        zero_rate_interaction: bool = False,
    ) -> np.ndarray:
        """Normalized bare land price (€/m²) for a standard 500 m² plot."""
        assert self.alpha_ is not None
        X_l = self.land_design.transform(
            df,
            override_quarter=override_quarter,
            zero_rate_interaction=zero_rate_interaction,
        )
        return np.exp(X_l @ self.alpha_) / REF_LOT_SIZE_M2

    def predict_structure_value(self, df_houses: pl.DataFrame) -> np.ndarray:
        assert self.beta_ is not None
        X_b = self.bati_design.transform(df_houses)
        sb_bt01 = df_houses["surface_bati_maison"].to_numpy() * df_houses["bt01_idx_2020"].fill_null(1.0).to_numpy()
        return self.c_2020_est_ * sb_bt01 * np.exp(X_b @ self.beta_)

    def predict_total_price(self, df_houses: pl.DataFrame) -> np.ndarray:
        return self.predict_land_value(df_houses, as_tab=False) + self.predict_structure_value(df_houses)

    def quarterly_land_index(self) -> pl.DataFrame:
        """Return the estimated quarterly bare land log-index (ref = 2020Q1 -> 100.0)."""
        assert self.alpha_ is not None and self.land_design.col_names_ is not None
        coef_map = dict(zip(self.land_design.col_names_, self.alpha_))
        rows = [{"quarter": self.land_design.ref_quarter, "log_idx": 0.0, "land_idx_2020q1": 100.0}]
        for name, val in coef_map.items():
            if name.startswith("q_"):
                q = name[2:]
                rows.append({"quarter": q, "log_idx": float(val), "land_idx_2020q1": 100.0 * float(np.exp(val))})
        return pl.DataFrame(rows).sort("quarter")

    def named_land_coefficients(self) -> dict[str, float]:
        assert self.alpha_ is not None and self.land_design.col_names_ is not None
        return {
            k: float(v)
            for k, v in zip(self.land_design.col_names_, self.alpha_)
            if not k.startswith("rbf_")
        }


class M4GBDTBenchmark:
    """Non-parametric ML benchmark (HistGradientBoostingRegressor on log bare-land price).

    Used in two modes:
    - `mode='tab_only'`: trained strictly on TAB (tests whether built houses add value over pure TAB).
    - `mode='joint_residual'`: trained jointly on TAB + M3-implied house land values.
    """

    def __init__(self, max_iter: int = 350, max_depth: int = 8, learning_rate: float = 0.05) -> None:
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=42,
        )

    @staticmethod
    def _features(df: pl.DataFrame) -> np.ndarray:
        plu_map = {"U": 0.0, "AUc": 1.0, "AUs": 2.0, "N": 3.0, "A": 4.0}
        plu_arr = np.array(
            [plu_map.get(v, 5.0) for v in df["plu_typezone"].fill_null("M").to_list()],
            dtype=np.float64,
        ) if "plu_typezone" in df.columns else np.zeros(df.height)

        return np.column_stack(
            [
                df["x_l93"].to_numpy() / 1000.0,
                df["y_l93"].to_numpy() / 1000.0,
                df["dist_cbd_km"].to_numpy(),
                np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 1.0)),
                df["annee"].to_numpy() + (df["trimestre"].to_numpy() - 1) / 4.0,
                df["fr_mortgage_lag4m"].fill_null(1.5).to_numpy() if "fr_mortgage_lag4m" in df.columns else np.zeros(df.height),
                np.log1p(np.maximum(df["dist_rail_heavy_m"].fill_null(5000.0).to_numpy(), 0.0)) if "dist_rail_heavy_m" in df.columns else np.zeros(df.height),
                np.log1p(np.maximum(df["dist_metro_m"].fill_null(20000.0).to_numpy(), 0.0)) if "dist_metro_m" in df.columns else np.zeros(df.height),
                df["compacite"].fill_null(0.7).to_numpy() if "compacite" in df.columns else np.full(df.height, 0.7),
                plu_arr,
            ]
        )

    def fit(self, df_train: pl.DataFrame, y_land_value: np.ndarray, sample_weight: np.ndarray | None = None) -> M4GBDTBenchmark:
        X = self._features(df_train)
        mask = np.isfinite(y_land_value) & (y_land_value > 1000.0)
        sw = sample_weight[mask] if sample_weight is not None else None
        self.model.fit(X[mask], np.log(y_land_value[mask]), sample_weight=sw)
        return self

    def predict_land_value(self, df: pl.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(self._features(df)))


def compute_spatial_conformal_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    folds: np.ndarray,
    groups: np.ndarray | None = None,
    alphas: tuple[float, ...] = (0.20, 0.10),
) -> dict[str, Any]:
    """Compute out-of-fold Mondrian Spatial Conformal intervals in log space (zero leakage).

    For each spatial fold k, calibrates the (1 - alpha) quantile of absolute log-residuals
    `|log(y) - log(y_hat)|` on the OTHER 4 spatial folds (stratified by `groups`, e.g., ring),
    and evaluates empirical coverage and multiplicative width on held-out fold k.
    """
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt = y_true[valid]
    yp = y_pred[valid]
    fl = folds[valid]
    grp = groups[valid] if groups is not None else np.full(len(yt), "all")

    abs_log_err = np.abs(np.log(yt) - np.log(yp))
    unique_folds = np.unique(fl)
    unique_groups = np.unique(grp)

    summary: dict[str, Any] = {}
    for alpha in alphas:
        nom = round((1.0 - alpha) * 100)
        q_hat = np.zeros(len(yt), dtype=np.float64)
        for k in unique_folds:
            cal_mask = fl != k
            val_mask = fl == k
            for g in unique_groups:
                cm = cal_mask & (grp == g)
                vm = val_mask & (grp == g)
                if not vm.any():
                    continue
                scores = abs_log_err[cm] if cm.sum() >= 20 else abs_log_err[cal_mask]
                n_cal = len(scores)
                q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
                q_hat[vm] = float(np.quantile(scores, q_level))

        lo = yp * np.exp(-q_hat)
        hi = yp * np.exp(q_hat)
        covered = (yt >= lo) & (yt <= hi)
        by_group = {}
        for g in unique_groups:
            gm = grp == g
            if gm.sum() < 10:
                continue
            by_group[str(g)] = {
                "n": int(gm.sum()),
                "empirical_coverage_pct": 100.0 * float(np.mean(covered[gm])),
                "median_log_halfwidth": float(np.median(q_hat[gm])),
                "median_mult_factor": float(np.exp(np.median(q_hat[gm]))),
            }
        summary[f"cov_{nom}"] = {
            "nominal_pct": nom,
            "empirical_coverage_pct": 100.0 * float(np.mean(covered)),
            "median_log_halfwidth": float(np.median(q_hat)),
            "median_mult_factor": float(np.exp(np.median(q_hat))),
            "by_group": by_group,
        }
    return summary
