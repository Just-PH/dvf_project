"""Phase 1 econometric baselines for bare land value estimation (Maisons -> blind validation on TAB).

Implements:
1. IAAO mass-appraisal & fiscal equity metrics (Median Ratio, MdAPE, COD, PRD, PRB).
2. Multi-scale Thin-Plate Spline spatial basis in Lambert-93 (EPSG:2154) with contextual drift.
3. M1 — Residual Cost Approach (Davis & Palumbo 2008 / FHFA 2021) with explicit sensitivity
   to construction cost level and depreciation curve.
4. M2 — Non-Linear Additive Builder's Model (Diewert, de Haan & Hendriks 2015) solved via
   exact analytical gradients in L-BFGS-B on log-price loss, in both `M2_free` (unanchored c_S)
   and `M2_anchored` (c_S anchored to INSEE BT01) variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge

# Reference lot size (m²) for normalized unit land price p_L(s, z, t)
REF_LOT_SIZE_M2 = 500.0

CONSTRUCTION_PERIODS: list[tuple[str, float, float]] = [
    ("pre_1914", 1700, 1914),
    ("1914_1944", 1914, 1945),
    ("1945_1960", 1945, 1961),
    ("1961_1974", 1961, 1975),
    ("1975_1989", 1975, 1990),
    ("1990_2004", 1990, 2005),
    ("2005_2014", 2005, 2015),
    ("post_2015", 2015, 2030),
]

DPE_LEVELS = ["A", "B", "C", "D", "E", "F", "G"]
PLU_ZONES = ["U", "AUc", "AUs", "A", "N"]


def compute_iaao_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard IAAO mass-appraisal accuracy and vertical/horizontal equity metrics."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 5:
        return {
            "n": float(len(yt)),
            "median_ratio": np.nan,
            "mean_ratio": np.nan,
            "mdape_pct": np.nan,
            "cod_pct": np.nan,
            "prd": np.nan,
            "prb": np.nan,
            "r2_log": np.nan,
        }

    ratios = yp / yt
    # Trim extreme 0.5% ratio tails per IAAO guidance to prevent single data-entry errors dominating mean/PRD
    lo, hi = np.quantile(ratios, [0.005, 0.995])
    trim = (ratios >= lo) & (ratios <= hi)
    r_trim = ratios[trim]
    yt_t = yt[trim]
    yp_t = yp[trim]

    med_r = float(np.median(ratios))
    mean_r = float(np.mean(r_trim))
    weighted_mean_r = float(np.sum(yp_t) / np.sum(yt_t))
    mdape = 100.0 * float(np.median(np.abs(ratios - 1.0)))
    cod = 100.0 * float(np.mean(np.abs(r_trim - np.median(r_trim))) / np.median(r_trim))
    prd = float(mean_r / weighted_mean_r) if weighted_mean_r > 0 else np.nan

    # IAAO Price-Related Bias (PRB)
    proxy_val = 0.5 * (yt_t + yp_t / np.median(r_trim))
    x_prb = np.log2(np.maximum(proxy_val, 1.0))
    y_prb = (r_trim / np.median(r_trim)) - 1.0
    x_c = x_prb - np.mean(x_prb)
    denom = float(np.dot(x_c, x_c))
    prb = float(np.dot(x_c, y_prb) / denom) if denom > 0 else np.nan

    # R² in log space
    ly = np.log(yt)
    lyp = np.log(yp)
    ss_res = float(np.sum((ly - lyp) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2_log = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "n": float(len(yt)),
        "median_ratio": med_r,
        "mean_ratio": mean_r,
        "mdape_pct": mdape,
        "cod_pct": cod,
        "prd": prd,
        "prb": prb,
        "r2_log": r2_log,
    }


def _assign_period_index(years: np.ndarray) -> np.ndarray:
    """Map construction year to index in CONSTRUCTION_PERIODS, or -1 if missing."""
    idx = np.full(len(years), -1, dtype=np.int32)
    valid = np.isfinite(years)
    yv = years[valid]
    out = np.full(len(yv), -1, dtype=np.int32)
    for k, (_, lo, hi) in enumerate(CONSTRUCTION_PERIODS):
        m = (yv >= lo) & (yv < hi)
        out[m] = k
    idx[valid] = out
    return idx


def _build_material_flags(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Group BDNB wall material text into clean, interpretable economic categories."""
    if "bdnb_mat_mur" not in df.columns:
        n = df.height
        return {"mat_pierre": np.zeros(n), "mat_brique": np.zeros(n), "mat_meuliere": np.zeros(n)}
    s = df["bdnb_mat_mur"].fill_null("").str.to_uppercase()
    return {
        "mat_pierre": s.str.contains("PIERRE").cast(pl.Float64).to_numpy(),
        "mat_brique": s.str.contains("BRIQUE").cast(pl.Float64).to_numpy(),
        "mat_meuliere": s.str.contains("MEULIERE").cast(pl.Float64).to_numpy(),
    }


@dataclass
class LandFeatureDesign:
    """Builds the smooth Lambert-93 spatial + temporal + contextual land design matrix."""

    n_knots: int = 180
    include_plu: bool = True
    include_cadastre_shape: bool = True
    include_amenities: bool = True
    years_ref: int = 2020
    knots_xy_: np.ndarray | None = None
    xy_mean_: np.ndarray | None = None
    xy_std_: np.ndarray | None = None
    years_: list[int] | None = None
    col_names_: list[str] | None = None
    spline_mask_: np.ndarray | None = None
    cont_stats_: dict[str, tuple[float, float]] | None = None

    def fit(self, df: pl.DataFrame) -> LandFeatureDesign:
        xy = np.column_stack([df["x_l93"].to_numpy() / 1000.0, df["y_l93"].to_numpy() / 1000.0])
        self.xy_mean_ = np.nanmean(xy, axis=0)
        self.xy_std_ = np.maximum(np.nanstd(xy, axis=0), 1.0)
        xy_s = (xy - self.xy_mean_) / self.xy_std_

        # Data-driven knot placement via MiniBatchKMeans (more knots in dense areas)
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(xy_s), size=min(len(xy_s), 50_000), replace=False)
        km = MiniBatchKMeans(
            n_clusters=min(self.n_knots, len(sample_idx)),
            random_state=42,
            batch_size=4096,
            n_init=3,
        )
        km.fit(xy_s[sample_idx])
        self.knots_xy_ = km.cluster_centers_

        self.years_ = sorted(int(y) for y in df["annee"].drop_nulls().unique().to_list() if int(y) != self.years_ref)

        # Store standardization stats for continuous contextual variables
        self.cont_stats_ = {}
        for name, vals in self._raw_continuous(df).items():
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            filled = np.where(np.isfinite(vals), vals, med)
            std = float(np.std(filled))
            self.cont_stats_[name] = (med, std if std > 1e-8 else 1.0)

        # Dry-run transform on 2 rows to cache column names & spline penalty mask
        self._build_matrix(df.head(2), record_meta=True)
        return self

    def _raw_continuous(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "log_dist_cbd": np.log1p(np.maximum(df["dist_cbd_km"].to_numpy(), 0.0)),
        }
        if self.include_cadastre_shape and "compacite" in df.columns:
            out["compacite"] = df["compacite"].to_numpy()
        if self.include_amenities:
            if "dist_rail_heavy_m" in df.columns:
                out["log_dist_rail"] = np.log1p(np.maximum(df["dist_rail_heavy_m"].to_numpy(), 0.0))
            if "dist_metro_m" in df.columns:
                out["log_dist_metro"] = np.log1p(np.maximum(df["dist_metro_m"].to_numpy(), 0.0))
            if "n_rail_1km" in df.columns:
                out["log_n_rail_1km"] = np.log1p(np.maximum(df["n_rail_1km"].to_numpy().astype(float), 0.0))
            if "filo_pop_dens_km2" in df.columns:
                out["log_pop_dens"] = np.log1p(np.maximum(df["filo_pop_dens_km2"].to_numpy(), 0.0))
            if "filo_rev_moy_ind" in df.columns:
                rev = df["filo_rev_moy_ind"].to_numpy()
                out["log_rev_moy"] = np.where(np.isfinite(rev) & (rev > 0), np.log(rev), np.nan)
            if "filo_part_log_soc" in df.columns:
                out["part_log_soc"] = df["filo_part_log_soc"].to_numpy()
            if "filo_part_pauv" in df.columns:
                out["part_pauv"] = df["filo_part_pauv"].to_numpy()
            if "bdnb_is_qpv" in df.columns:
                out["is_qpv"] = df["bdnb_is_qpv"].fill_null(False).cast(pl.Float64).to_numpy()
        return out

    def _build_matrix(self, df: pl.DataFrame, record_meta: bool = False) -> np.ndarray:
        assert self.knots_xy_ is not None and self.xy_mean_ is not None and self.xy_std_ is not None
        assert self.years_ is not None and self.cont_stats_ is not None

        n = df.height
        xy = np.column_stack([df["x_l93"].to_numpy() / 1000.0, df["y_l93"].to_numpy() / 1000.0])
        xy_s = (xy - self.xy_mean_) / self.xy_std_

        cols: list[np.ndarray] = [np.ones(n), xy_s[:, 0], xy_s[:, 1]]
        names: list[str] = ["intercept", "x_std", "y_std"]
        is_spline: list[bool] = [False, False, False]

        # Multi-scale Gaussian RBF spatial basis in standardized Lambert-93 coordinates:
        # Bounded in [0, 1], locally supported, and well-conditioned even at IDF borders.
        dists_sq = cdist(xy_s, self.knots_xy_, metric="sqeuclidean")
        # Local scale (~median nearest-knot spacing * 1.5) + macro scale (3x wider)
        knot_d = cdist(self.knots_xy_, self.knots_xy_, metric="euclidean")
        np.fill_diagonal(knot_d, np.inf)
        bw_local = float(np.median(np.min(knot_d, axis=1))) * 1.8
        bw_local = max(bw_local, 0.15)
        rbf_local = np.exp(-0.5 * dists_sq / (bw_local**2))
        cols.append(rbf_local)
        names.extend([f"tps_{k}" for k in range(self.knots_xy_.shape[0])])
        is_spline.extend([True] * self.knots_xy_.shape[0])

        # Annual time fixed effects (ref = 2020)
        yr_arr = df["annee"].to_numpy()
        for y in self.years_:
            cols.append((yr_arr == y).astype(np.float64))
            names.append(f"year_{y}")
            is_spline.append(False)

        # Continuous location & amenity drift features
        raw_cont = self._raw_continuous(df)
        for name, (med, std) in self.cont_stats_.items():
            vals = raw_cont[name]
            filled = np.where(np.isfinite(vals), vals, med)
            cols.append((filled - med) / std)
            names.append(name)
            is_spline.append(False)

        # PLU zoning fixed effects (ref = U)
        if self.include_plu and "plu_typezone" in df.columns:
            plu_arr = df["plu_typezone"].fill_null("MISSING").to_numpy()
            for z in ["AUc", "AUs", "A", "N", "MISSING"]:
                cols.append((plu_arr == z).astype(np.float64))
                names.append(f"plu_{z}")
                is_spline.append(False)

        # Multi-parcel indicator (control for assembled plots)
        if "is_mono_parcelle" in df.columns:
            cols.append((~df["is_mono_parcelle"].fill_null(True).to_numpy()).astype(np.float64))
            names.append("is_multi_parcelle")
            is_spline.append(False)

        X = np.column_stack(cols)
        if record_meta:
            self.col_names_ = names
            self.spline_mask_ = np.array(is_spline, dtype=bool)
        return X

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        return self._build_matrix(df, record_meta=False)


@dataclass
class BuildingFeatureDesign:
    """Builds the structural building covariate matrix X_B (zero location features!)."""

    include_bdnb: bool = True
    include_dpe: bool = True
    col_names_: list[str] | None = None
    cont_stats_: dict[str, tuple[float, float]] | None = None

    def fit(self, df: pl.DataFrame) -> BuildingFeatureDesign:
        self.cont_stats_ = {}
        for name, vals in self._raw_continuous(df).items():
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            filled = np.where(np.isfinite(vals), vals, med)
            std = float(np.std(filled))
            self.cont_stats_[name] = (med, std if std > 1e-8 else 1.0)
        self._build_matrix(df.head(2), record_meta=True)
        return self

    def _raw_continuous(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        sb = np.maximum(df["surface_bati_maison"].to_numpy(), 1.0)
        pieces = np.maximum(df["nb_pieces"].to_numpy().astype(float), 1.0)
        out: dict[str, np.ndarray] = {
            "log_sb_rel": np.log(sb / 100.0),  # Economies of scale in construction cost per m²
            "surf_par_piece": sb / pieces,
        }
        if self.include_bdnb:
            if "bdnb_hauteur_mean" in df.columns:
                out["bdnb_hauteur"] = df["bdnb_hauteur_mean"].to_numpy()
            if "bdnb_nb_niveau" in df.columns:
                out["bdnb_nb_niveau"] = df["bdnb_nb_niveau"].to_numpy()
        return out

    def _build_matrix(self, df: pl.DataFrame, record_meta: bool = False) -> np.ndarray:
        assert self.cont_stats_ is not None
        cols: list[np.ndarray] = []
        names: list[str] = []

        # Continuous structural features
        raw_cont = self._raw_continuous(df)
        for name, (med, std) in self.cont_stats_.items():
            vals = raw_cont[name]
            filled = np.where(np.isfinite(vals), vals, med)
            cols.append((filled - med) / std)
            names.append(name)

        # Dépendance (garage/cellar)
        cols.append(df["has_dependance"].fill_null(False).cast(pl.Float64).to_numpy())
        names.append("has_dependance")

        # BDNB construction period (ref = 1990_2004, clean modern baseline) + materials + heritage
        if self.include_bdnb and "annee_construction_best" in df.columns:
            p_idx = _assign_period_index(df["annee_construction_best"].to_numpy())
            ref_idx = next(k for k, (nm, _, _) in enumerate(CONSTRUCTION_PERIODS) if nm == "1990_2004")
            for k, (nm, _, _) in enumerate(CONSTRUCTION_PERIODS):
                if k == ref_idx:
                    continue
                cols.append((p_idx == k).astype(np.float64))
                names.append(f"period_{nm}")
            cols.append((p_idx == -1).astype(np.float64))
            names.append("period_missing")

            mats = _build_material_flags(df)
            for mk, mv in mats.items():
                cols.append(mv)
                names.append(mk)

            if "bdnb_bati_patrimonial" in df.columns:
                cols.append(df["bdnb_bati_patrimonial"].fill_null(False).cast(pl.Float64).to_numpy())
                names.append("bati_patrimonial")

        # DPE energy class (ref = D)
        if self.include_dpe and "dpe_classe_clean" in df.columns:
            dpe_arr = df["dpe_classe_clean"].fill_null("MISSING").to_numpy()
            for lvl in ["A", "B", "C", "E", "F", "G", "MISSING"]:
                cols.append((dpe_arr == lvl).astype(np.float64))
                names.append(f"dpe_{lvl}")

        X = np.column_stack(cols)
        if record_meta:
            self.col_names_ = names
        return X

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        return self._build_matrix(df, record_meta=False)


def compute_m1_residual_land_values(
    df_houses: pl.DataFrame,
    c_2020: float = 2000.0,
    depreciation_mode: str = "linear_age",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute parcel-level M1 residual land value V_L = P - V_B and structure value V_B.

    Depreciation modes:
    - `none`: delta = 0 (raw replacement cost)
    - `linear_age`: delta = min(0.50, 0.007 * age), defaulting to 0.25 if age missing
    - `dpe_age`: age depreciation (0.005/yr capped at 0.40) + DPE adjustment (-10% A/B .. +12% G)
    """
    price = df_houses["valeur_fonciere"].to_numpy()
    sb = df_houses["surface_bati_maison"].to_numpy()
    bt01 = df_houses["bt01_idx_2020"].fill_null(1.0).to_numpy()
    age = df_houses["age_bati_vente"].to_numpy() if "age_bati_vente" in df_houses.columns else np.full(len(price), np.nan)

    if depreciation_mode == "none":
        delta = np.zeros(len(price), dtype=np.float64)
    elif depreciation_mode == "linear_age":
        age_f = np.where(np.isfinite(age), np.clip(age, 0.0, 120.0), 35.0)
        delta = np.minimum(0.50, 0.007 * age_f)
    elif depreciation_mode == "dpe_age":
        age_f = np.where(np.isfinite(age), np.clip(age, 0.0, 120.0), 35.0)
        base_d = np.minimum(0.40, 0.005 * age_f)
        dpe_adj_map = {"A": -0.10, "B": -0.07, "C": -0.03, "D": 0.0, "E": 0.04, "F": 0.08, "G": 0.12}
        dpe_s = df_houses["dpe_classe_clean"].fill_null("D").to_list() if "dpe_classe_clean" in df_houses.columns else ["D"] * len(price)
        dpe_adj = np.array([dpe_adj_map.get(c, 0.0) for c in dpe_s], dtype=np.float64)
        delta = np.clip(base_d + dpe_adj, 0.0, 0.60)
    else:
        raise ValueError(f"Unknown depreciation_mode: {depreciation_mode}")

    v_b = c_2020 * bt01 * sb * (1.0 - delta)
    v_l = price - v_b
    return v_l, v_b


class M1ResidualSpatialModel:
    """M1 Residual Cost Approach + smooth Lambert-93 spatial field fitted strictly on houses."""

    def __init__(
        self,
        c_2020: float = 2000.0,
        depreciation_mode: str = "linear_age",
        ridge_alpha: float = 25.0,
        n_knots: int = 180,
        include_plu: bool = True,
        include_amenities: bool = True,
    ) -> None:
        self.c_2020 = c_2020
        self.depreciation_mode = depreciation_mode
        self.ridge_alpha = ridge_alpha
        self.land_design = LandFeatureDesign(
            n_knots=n_knots,
            include_plu=include_plu,
            include_amenities=include_amenities,
        )
        self.ridge_: Ridge | None = None
        self.gamma_: float = 0.7
        self.pct_negative_train_: float = 0.0

    def fit(self, df_houses: pl.DataFrame) -> M1ResidualSpatialModel:
        v_l, _ = compute_m1_residual_land_values(
            df_houses, c_2020=self.c_2020, depreciation_mode=self.depreciation_mode
        )
        pos = v_l > 5000.0  # Positive residual land value (> 5k €)
        self.pct_negative_train_ = 100.0 * float(np.mean(v_l <= 0.0))

        df_pos = df_houses.filter(pl.Series(pos))
        y_log_vl = np.log(v_l[pos])

        self.land_design.fit(df_pos)
        X_land = self.land_design.transform(df_pos)
        log_lot = np.log(np.maximum(df_pos["surface_terrain_dvf"].to_numpy(), 1.0) / REF_LOT_SIZE_M2)
        # Drop constant column 0 from X_land because Ridge(fit_intercept=True) handles unpenalized intercept
        X_full = np.column_stack([X_land[:, 1:], log_lot])

        self.ridge_ = Ridge(alpha=self.ridge_alpha, fit_intercept=True)
        self.ridge_.fit(X_full, y_log_vl)
        self.gamma_ = float(self.ridge_.coef_[-1])
        return self

    def predict_land_value(self, df: pl.DataFrame) -> np.ndarray:
        """Predict total bare land value V_L for any parcel (house or held-out TAB)."""
        assert self.ridge_ is not None
        X_land = self.land_design.transform(df)
        log_lot = np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 1.0) / REF_LOT_SIZE_M2)
        X_full = np.column_stack([X_land[:, 1:], log_lot])
        return np.exp(self.ridge_.predict(X_full))

    def predict_unit_land_price_ref500(self, df: pl.DataFrame) -> np.ndarray:
        """Normalized unit land price (€/m²) for a standard 500 m² plot at location (s, z, t)."""
        assert self.ridge_ is not None
        X_land = self.land_design.transform(df)
        coef_land = self.ridge_.coef_[:-1]
        return np.exp(float(self.ridge_.intercept_) + X_land[:, 1:] @ coef_land) / REF_LOT_SIZE_M2


class M2BuildersModel:
    """Non-Linear Additive Builder's Model (Diewert, de Haan & Hendriks 2015).

    P_i = exp(Phi_land_i @ alpha) * (S_land_i / 500)^gamma
          + exp(log_cS) * BT01_i * S_bati_i * exp(X_bati_i @ beta)

    Solved via exact analytical gradients (L-BFGS-B) on relative log-price squared error.
    Supports both:
    - `anchor_c_2020=None` (`M2_free`): estimates c_S freely from built houses.
    - `anchor_c_2020=2000.0` (`M2_anchored`): fixes c_S to exogenous BT01 replacement cost.
    """

    def __init__(
        self,
        anchor_c_2020: float | None = 2000.0,
        n_knots: int = 180,
        lam_spline: float = 1e-4,
        lam_other: float = 1e-5,
        lam_beta: float = 1e-4,
        include_plu: bool = True,
        include_cadastre_shape: bool = True,
        include_amenities: bool = True,
        include_bdnb: bool = True,
        include_dpe: bool = True,
        maxiter: int = 250,
    ) -> None:
        self.anchor_c_2020 = anchor_c_2020
        self.lam_spline = lam_spline
        self.lam_other = lam_other
        self.lam_beta = lam_beta
        self.maxiter = maxiter
        self.land_design = LandFeatureDesign(
            n_knots=n_knots,
            include_plu=include_plu,
            include_cadastre_shape=include_cadastre_shape,
            include_amenities=include_amenities,
        )
        self.bati_design = BuildingFeatureDesign(
            include_bdnb=include_bdnb,
            include_dpe=include_dpe,
        )
        self.alpha_: np.ndarray | None = None
        self.gamma_: float = 0.65
        self.c_2020_est_: float = 2000.0
        self.beta_: np.ndarray | None = None
        self.opt_result_: Any = None

    def fit(self, df_houses: pl.DataFrame) -> M2BuildersModel:
        self.land_design.fit(df_houses)
        self.bati_design.fit(df_houses)

        X_land = self.land_design.transform(df_houses)
        X_bati = self.bati_design.transform(df_houses)
        log_lot = np.log(np.maximum(df_houses["surface_terrain_dvf"].to_numpy(), 1.0) / REF_LOT_SIZE_M2)
        sb_bt01 = df_houses["surface_bati_maison"].to_numpy() * df_houses["bt01_idx_2020"].fill_null(1.0).to_numpy()
        log_price = np.log(df_houses["valeur_fonciere"].to_numpy())

        n_obs, p_land = X_land.shape
        p_bati = X_bati.shape[1]

        # Regularization vector on alpha (penalize spline weights stronger, never intercept)
        assert self.land_design.spline_mask_ is not None
        reg_alpha = np.where(self.land_design.spline_mask_, self.lam_spline, self.lam_other)
        reg_alpha[0] = 0.0

        # Smart initialization from M1 residual ridge (unpenalized intercept!)
        init_c = self.anchor_c_2020 if self.anchor_c_2020 is not None else 1800.0
        v_l_init, _ = compute_m1_residual_land_values(df_houses, c_2020=init_c, depreciation_mode="linear_age")
        v_l_clip = np.maximum(v_l_init, 0.15 * df_houses["valeur_fonciere"].to_numpy())
        ridge_init = Ridge(alpha=25.0, fit_intercept=True).fit(
            np.column_stack([X_land[:, 1:], log_lot]), np.log(v_l_clip)
        )
        alpha0 = np.concatenate([[float(ridge_init.intercept_)], ridge_init.coef_[: p_land - 1]])
        gamma0 = float(np.clip(ridge_init.coef_[-1], 0.15, 0.95))
        beta0 = np.zeros(p_bati, dtype=np.float64)

        free_c = self.anchor_c_2020 is None
        if free_c:
            theta0 = np.concatenate([alpha0, [gamma0, np.log(init_c)], beta0])
        else:
            log_c_fixed = float(np.log(self.anchor_c_2020))
            theta0 = np.concatenate([alpha0, [gamma0], beta0])

        # Bounds: gamma in [0.05, 1.15]; if free_c, c_2020 in [500, 5000] €/m²; beta in [-1.5, 1.5]
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * p_land
        bounds.append((0.05, 1.15))
        if free_c:
            bounds.append((np.log(500.0), np.log(5000.0)))
        bounds.extend([(-1.5, 1.5)] * p_bati)

        inv_n = 1.0 / n_obs

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = theta[:p_land]
            gamma = theta[p_land]
            if free_c:
                log_c = theta[p_land + 1]
                beta = theta[p_land + 2 :]
            else:
                log_c = log_c_fixed
                beta = theta[p_land + 1 :]

            eta_l = np.clip(X_land @ alpha + gamma * log_lot, -10.0, 25.0)
            eta_b = np.clip(log_c + X_bati @ beta, -5.0, 15.0)

            v_l = np.exp(eta_l)
            v_b = sb_bt01 * np.exp(eta_b)
            p_hat = v_l + v_b
            log_p_hat = np.log(p_hat)

            diff = log_p_hat - log_price
            loss = (
                inv_n * float(np.dot(diff, diff))
                + float(np.dot(reg_alpha * alpha, alpha))
                + self.lam_beta * float(np.dot(beta, beta))
            )

            r = (2.0 * inv_n) * diff
            w_l = v_l / p_hat
            w_b = v_b / p_hat

            rw_l = r * w_l
            rw_b = r * w_b

            g_alpha = X_land.T @ rw_l + 2.0 * (reg_alpha * alpha)
            g_gamma = float(np.dot(rw_l, log_lot))
            g_beta = X_bati.T @ rw_b + 2.0 * self.lam_beta * beta

            if free_c:
                g_log_c = float(np.sum(rw_b))
                grad = np.concatenate([g_alpha, [g_gamma, g_log_c], g_beta])
            else:
                grad = np.concatenate([g_alpha, [g_gamma], g_beta])

            return loss, grad

        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )
        self.opt_result_ = res
        theta = res.x
        self.alpha_ = theta[:p_land].copy()
        self.gamma_ = float(theta[p_land])
        if free_c:
            self.c_2020_est_ = float(np.exp(theta[p_land + 1]))
            self.beta_ = theta[p_land + 2 :].copy()
        else:
            self.c_2020_est_ = float(self.anchor_c_2020)
            self.beta_ = theta[p_land + 1 :].copy()
        return self

    def predict_land_value(self, df: pl.DataFrame) -> np.ndarray:
        """Predict total bare land value V_L for any parcel (house or held-out TAB)."""
        assert self.alpha_ is not None
        X_land = self.land_design.transform(df)
        log_lot = np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 1.0) / REF_LOT_SIZE_M2)
        return np.exp(X_land @ self.alpha_ + self.gamma_ * log_lot)

    def predict_unit_land_price_ref500(self, df: pl.DataFrame) -> np.ndarray:
        """Normalized unit land price (€/m²) for a standard 500 m² plot."""
        assert self.alpha_ is not None
        X_land = self.land_design.transform(df)
        return np.exp(X_land @ self.alpha_) / REF_LOT_SIZE_M2

    def predict_structure_value(self, df_houses: pl.DataFrame) -> np.ndarray:
        assert self.beta_ is not None
        X_bati = self.bati_design.transform(df_houses)
        sb_bt01 = df_houses["surface_bati_maison"].to_numpy() * df_houses["bt01_idx_2020"].fill_null(1.0).to_numpy()
        return self.c_2020_est_ * sb_bt01 * np.exp(X_bati @ self.beta_)

    def predict_total_price(self, df_houses: pl.DataFrame) -> np.ndarray:
        return self.predict_land_value(df_houses) + self.predict_structure_value(df_houses)

    def building_coefficients(self) -> dict[str, float]:
        assert self.beta_ is not None and self.bati_design.col_names_ is not None
        return dict(zip(self.bati_design.col_names_, [float(v) for v in self.beta_]))

    def land_coefficients(self) -> dict[str, float]:
        assert self.alpha_ is not None and self.land_design.col_names_ is not None
        return dict(zip(self.land_design.col_names_, [float(v) for v in self.alpha_]))
