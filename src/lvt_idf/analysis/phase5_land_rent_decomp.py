"""Phase 5 Analysis:
1. Stage-1 Bare-Land Estimation Improvements (100% physical/regulatory/transit open data,
   ZERO socioeconomic confounders) + Sit@del Promoter-TAB & Urban Teardown Validation.
2. Stage-2 Honest Partial Decomposition of Land Rent ("What is Land Value Made Of?"):
   Exact Shapley-Owen R², unique lower bounds, standalone upper bounds, explicit
   shared/spatial-sorting variance, and within-commune conditional elasticities across:
     - B1: Transit & Job Accessibility (IDFM GTFS morning-peak travel times & frequency)
     - B2: PLU Zoning & Buildability (GPU PLU + BDNB local/zone FAR & height)
     - B3: Physical Environment, Noise & Heritage (DGAC Airport PEB, IGN motorways/rivers, flood/clay risks, ABF)
     - B4: "The People" (DEPP public middle-school IPS + Filosofi 200 m income/social mix)
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any

import numpy as np
import polars as pl
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from lvt_idf.models.phase1_baselines import compute_iaao_metrics
from lvt_idf.models.phase3_cama_eval import _assign_1km_folds

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure Mathematical Core: Exact Shapley-Owen & Bounded Variance Decomposition
# ---------------------------------------------------------------------------


def compute_exact_shapley_decomposition(
    subset_r2: dict[frozenset[str], float],
    block_names: list[str],
) -> dict[str, Any]:
    """Compute exact Shapley-Owen attributions, unique lower bounds, solo upper bounds & shared variance.

    Given R²(S) for every subset S of `block_names` (with R²(empty) = 0.0):
      - Unique lower bound:  unique_k = R²(all) - R²(all \\ {k})
      - Standalone upper bound: solo_k = R²({k})
      - Exact Shapley value: phi_k = sum_{S subseteq N\\{k}} |S|!(n-|S|-1)!/n! * [R²(S U {k}) - R²(S)]
      - Exact additivity:    sum_k phi_k == R²(all)
      - Shared/sorting mass: shared_total = R²(all) - sum_k unique_k
    """
    n = len(block_names)
    full_set = frozenset(block_names)
    r2_full = float(subset_r2[full_set])

    shapley: dict[str, float] = {}
    unique: dict[str, float] = {}
    solo: dict[str, float] = {}

    for b in block_names:
        others = [x for x in block_names if x != b]
        phi = 0.0
        for r in range(len(others) + 1):
            weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for comb in itertools.combinations(others, r):
                s = frozenset(comb)
                s_with = s | {b}
                phi += weight * (float(subset_r2[s_with]) - float(subset_r2[s]))
        shapley[b] = float(phi)
        unique[b] = float(r2_full - float(subset_r2[full_set - {b}]))
        solo[b] = float(subset_r2[frozenset([b])])

    sum_unique = float(sum(unique.values()))
    shared_total = float(r2_full - sum_unique)

    # Pairwise shared overlap (Venn 2-way overlap ignoring higher-order): R²(A) + R²(B) - R²(A U B)
    pairwise_overlap: dict[str, float] = {}
    for a, b in itertools.combinations(block_names, 2):
        ov = float(subset_r2[frozenset([a])] + subset_r2[frozenset([b])] - subset_r2[frozenset([a, b])])
        pairwise_overlap[f"{a}_x_{b}"] = ov

    return {
        "r2_full": r2_full,
        "shapley": shapley,
        "shapley_share_pct": {k: (100.0 * v / r2_full if r2_full > 1e-9 else 0.0) for k, v in shapley.items()},
        "unique_lower_bound": unique,
        "solo_upper_bound": solo,
        "sum_unique": sum_unique,
        "shared_sorting_variance": shared_total,
        "shared_sorting_pct_of_explained": (100.0 * shared_total / r2_full if r2_full > 1e-9 else 0.0),
        "pairwise_overlap": pairwise_overlap,
    }


def _ols_r2(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Fast weighted/unweighted OLS R² with intercept via ridge-stabilized lstsq."""
    if X.shape[1] == 0:
        return 0.0
    n = len(y)
    # Standardize columns for numerical stability
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    keep = sd > 1e-10
    if not np.any(keep):
        return 0.0
    Xs = (X[:, keep] - mu[keep]) / sd[keep]
    design = np.column_stack([np.ones(n), Xs])

    if weights is not None:
        sw = np.sqrt(np.maximum(weights, 1e-12))
        beta, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        pred = design @ beta
        y_bar = np.average(y, weights=weights)
        ss_res = float(np.sum(weights * (y - pred) ** 2))
        ss_tot = float(np.sum(weights * (y - y_bar) ** 2))
    else:
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ beta
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))


def _cv_gbdt_r2(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
) -> float:
    """5-fold out-of-sample CV R² using HistGradientBoosting (captures nonlinearities)."""
    if X.shape[1] == 0:
        return 0.0
    oof = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr = folds != k
        va = folds == k
        if va.sum() == 0 or tr.sum() < 50:
            continue
        m = HistGradientBoostingRegressor(
            max_iter=250,
            max_depth=7,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42 + int(k),
        )
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    valid = np.isfinite(oof)
    return float(max(0.0, r2_score(y[valid], oof[valid])))


def _remove_quarter_fe(y: np.ndarray, quarters: np.ndarray) -> np.ndarray:
    """Demean y by transaction quarter so macro/ECB time trends don't pollute spatial R²."""
    y_out = y.copy()
    for q in np.unique(quarters):
        m = quarters == q
        if np.any(m):
            y_out[m] -= np.mean(y[m])
    return y_out


# ---------------------------------------------------------------------------
# PART 1: Pure Physical/Regulatory/Transit CAMA Improvements + Teardowns
# ---------------------------------------------------------------------------


def _phase5_cama_features(
    df: pl.DataFrame,
    include_gtfs: bool = False,
    include_env: bool = False,
    include_sitadel_oracle: bool = False,
) -> np.ndarray:
    """Strictly non-social feature matrix for Stage-1 bare-land CAMA evaluation."""
    plu_map = {"U": 0.0, "AUc": 1.0, "AUs": 2.0, "N": 3.0, "A": 4.0}
    plu_arr = np.array(
        [plu_map.get(v, 5.0) for v in df["plu_typezone"].fill_null("M").to_list()],
        dtype=np.float64,
    )
    # Phase 3 baseline features (spatial + Euclidean transit + PLU + BDNB buildability)
    cols = [
        df["x_l93"].to_numpy() / 1000.0,
        df["y_l93"].to_numpy() / 1000.0,
        df["dist_cbd_km"].to_numpy(),
        np.log(np.maximum(df["surface_terrain_dvf"].to_numpy(), 1.0)),
        df["annee"].to_numpy() + (df["trimestre"].to_numpy() - 1) / 4.0,
        df["fr_mortgage_lag4m"].fill_null(1.5).to_numpy(),
        np.log1p(np.maximum(df["dist_rail_heavy_m"].fill_null(5000.0).to_numpy(), 0.0)),
        np.log1p(np.maximum(df["dist_metro_m"].fill_null(20000.0).to_numpy(), 0.0)),
        df["compacite"].fill_null(0.7).to_numpy(),
        plu_arr,
        df["is_mono_parcelle"].fill_null(True).cast(pl.Float64).to_numpy(),
        np.log1p(np.maximum(df["local250_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
        np.log1p(np.maximum(df["local250_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0)),
        df["local250_ces_p90"].fill_null(0.25).to_numpy(),
        np.log1p(np.maximum(df["pluzone_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
        np.log1p(np.maximum(df["pluzone_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0)),
        np.log1p(np.maximum(df["local250_max_log"].fill_null(1.0).to_numpy(), 0.0)),
    ]

    if include_gtfs:
        cols.extend(
            [
                df["transit_chatelet_min"].fill_null(60.0).to_numpy(),
                df["transit_ladefense_min"].fill_null(70.0).to_numpy(),
                df["transit_best_cbd_min"].fill_null(60.0).to_numpy(),
                np.log1p(np.maximum(df["peak_rail_freq_1km"].fill_null(0.0).to_numpy(), 0.0)),
            ]
        )

    if include_env:
        inond = (
            df["risque_inondation_debord"].fill_null("").cast(pl.Utf8).str.to_lowercase().str.contains("oui|fort|moyen|faible")
            .cast(pl.Float64)
            .to_numpy()
            if "risque_inondation_debord" in df.columns
            else np.zeros(df.height)
        )
        argile = (
            df["risque_argile"].fill_null("").cast(pl.Utf8).str.to_lowercase().str.contains("fort|moyen")
            .cast(pl.Float64)
            .to_numpy()
            if "risque_argile" in df.columns
            else np.zeros(df.height)
        )
        abf = (
            df["bdnb_contrainte_abf"].fill_null(False).cast(pl.Float64).to_numpy()
            if "bdnb_contrainte_abf" in df.columns
            else np.zeros(df.height)
        )
        cols.extend(
            [
                df["in_peb_airport"].fill_null(0.0).to_numpy(),
                df["in_peb_major_airport"].fill_null(0.0).to_numpy(),
                np.log1p(np.maximum(df["dist_highway_m"].fill_null(2000.0).to_numpy(), 0.0)),
                np.log1p(np.maximum(df["dist_river_m"].fill_null(2000.0).to_numpy(), 0.0)),
                inond,
                argile,
                abf,
                df["bdnb_altitude_m"].fill_null(80.0).to_numpy(),
                np.log1p(np.maximum(df["distance_monument_historique"].fill_null(2000.0).to_numpy(), 0.0)),
            ]
        )

    if include_sitadel_oracle:
        # Diagnostic upper bound: how much error comes from unobserved project density (promoter vs indiv)?
        cols.extend(
            [
                df["sitadel_is_promoter_project"].fill_null(False).cast(pl.Float64).to_numpy(),
                df["sitadel_is_indiv_project"].fill_null(False).cast(pl.Float64).to_numpy(),
                np.log1p(np.maximum(df["sitadel_lgt_crees_max"].fill_null(0).to_numpy(), 0.0)),
                np.log1p(np.maximum(df["sitadel_surf_hab_creee_max"].fill_null(0.0).to_numpy(), 0.0)),
            ]
        )

    return np.column_stack(cols)


def evaluate_stage1_improvements(
    tabs_p5: pl.DataFrame,
    houses_p5: pl.DataFrame,
    m3_model: Any,
) -> dict[str, Any]:
    """Evaluate Stage-1 CAMA gains from GTFS + Noise/Env + Sit@del promoter diagnosis & teardowns."""
    y_t = tabs_p5["valeur_fonciere"].to_numpy()
    rings = tabs_p5["couronne"].to_numpy()
    folds_5km = tabs_p5["cv_fold"].to_numpy()
    folds_1km = _assign_1km_folds(tabs_p5)
    is_prom = tabs_p5["sitadel_is_promoter_project"].fill_null(False).to_numpy()
    is_indiv = tabs_p5["sitadel_is_indiv_project"].fill_null(False).to_numpy()

    def _run_cv(X: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
        oof = np.full(len(y_t), np.nan)
        for k in range(5):
            tr = folds != k
            va = folds == k
            m = HistGradientBoostingRegressor(
                max_iter=450,
                max_depth=9,
                learning_rate=0.04,
                min_samples_leaf=20,
                l2_regularization=1.5,
                random_state=42 + k,
            )
            m.fit(X[tr], np.log(y_t[tr]))
            oof[va] = np.exp(m.predict(X[va]))
        return {
            "all": compute_iaao_metrics(y_t, oof),
            "petite_couronne": compute_iaao_metrics(y_t[rings == "petite_couronne"], oof[rings == "petite_couronne"]),
            "grande_couronne": compute_iaao_metrics(y_t[rings == "grande_couronne"], oof[rings == "grande_couronne"]),
            "non_promoter_tab": compute_iaao_metrics(y_t[~is_prom], oof[~is_prom]),
            "indiv_confirmed_tab": compute_iaao_metrics(y_t[is_indiv], oof[is_indiv]) if is_indiv.sum() >= 50 else {},
        }

    def _run_temporal(X: np.ndarray) -> dict[str, Any]:
        tr = (tabs_p5["annee"] <= 2023).to_numpy()
        va = (tabs_p5["annee"] >= 2024).to_numpy()
        m = HistGradientBoostingRegressor(
            max_iter=450,
            max_depth=9,
            learning_rate=0.04,
            min_samples_leaf=20,
            l2_regularization=1.5,
            random_state=42,
        )
        m.fit(X[tr], np.log(y_t[tr]))
        pred = np.exp(m.predict(X[va]))
        r_va = rings[va]
        p_va = is_prom[va]
        i_va = is_indiv[va]
        return {
            "all": compute_iaao_metrics(y_t[va], pred),
            "petite_couronne": compute_iaao_metrics(y_t[va][r_va == "petite_couronne"], pred[r_va == "petite_couronne"]),
            "grande_couronne": compute_iaao_metrics(y_t[va][r_va == "grande_couronne"], pred[r_va == "grande_couronne"]),
            "non_promoter_tab": compute_iaao_metrics(y_t[va][~p_va], pred[~p_va]),
            "indiv_confirmed_tab": compute_iaao_metrics(y_t[va][i_va], pred[i_va]) if i_va.sum() >= 30 else {},
        }

    specs = {
        "S0_phase3_baseline": (False, False, False),
        "S1_plus_gtfs_transit": (True, False, False),
        "S2_plus_gtfs_and_env_noise": (True, True, False),
        "S3_oracle_plus_sitadel_density": (True, True, True),
    }

    cama_results: dict[str, Any] = {}
    for name, (use_g, use_e, use_s) in specs.items():
        logger.info("Stage-1 CAMA ablation: %s ...", name)
        X = _phase5_cama_features(tabs_p5, include_gtfs=use_g, include_env=use_e, include_sitadel_oracle=use_s)
        cama_results[name] = {
            "cv_5km": _run_cv(X, folds_5km),
            "cv_1km": _run_cv(X, folds_1km),
            "temporal_2024_2026": _run_temporal(X),
        }

    # --- Sit@del Promoter vs Individual TAB Diagnostic ---
    tab_diag: dict[str, Any] = {}
    for ring_label, mask in [
        ("all_idf", np.ones(tabs_p5.height, dtype=bool)),
        ("petite_couronne", rings == "petite_couronne"),
        ("grande_couronne", rings == "grande_couronne"),
    ]:
        sub = tabs_p5.filter(pl.Series(mask))
        prom = sub.filter(pl.col("sitadel_is_promoter_project"))
        ind = sub.filter(pl.col("sitadel_is_indiv_project"))
        pm2_prom = float(prom["prix_m2_terrain"].median()) if prom.height > 0 else np.nan
        pm2_ind = float(ind["prix_m2_terrain"].median()) if ind.height > 0 else np.nan
        tab_diag[ring_label] = {
            "n_tab": sub.height,
            "n_matched_any_pc": int(sub["sitadel_has_pc_window"].sum()),
            "pct_matched_pc": round(100.0 * float(sub["sitadel_has_pc_window"].mean()), 1),
            "n_promoter_tab": prom.height,
            "pct_promoter_of_matched": round(100.0 * prom.height / max(int(sub["sitadel_has_pc_window"].sum()), 1), 1),
            "n_indiv_tab": ind.height,
            "median_pm2_promoter": round(pm2_prom, 1) if np.isfinite(pm2_prom) else None,
            "median_pm2_indiv": round(pm2_ind, 1) if np.isfinite(pm2_ind) else None,
            "promoter_to_indiv_ratio": round(pm2_prom / pm2_ind, 2) if (np.isfinite(pm2_prom) and np.isfinite(pm2_ind) and pm2_ind > 0) else None,
        }

    # --- Direct Validation via Urban Teardowns (Demolished Houses in DVF) ---
    teardowns = houses_p5.filter(
        pl.col("sitadel_is_teardown")
        & pl.col("surface_terrain_dvf").is_not_null()
        & (pl.col("surface_terrain_dvf").is_between(100.0, 5000.0))
        & pl.col("valeur_fonciere").is_not_null()
    )
    teardown_res: dict[str, Any] = {"n_teardowns": teardowns.height}
    if teardowns.height >= 20 and m3_model is not None:
        pred_m3_land_m2 = (
            m3_model.predict_land_value(teardowns, as_tab=True)
            / np.maximum(teardowns["surface_terrain_dvf"].to_numpy(), 1.0)
        )
        obs_td_m2 = (teardowns["valeur_fonciere"] / teardowns["surface_terrain_dvf"]).to_numpy()
        ratios = obs_td_m2 / np.maximum(pred_m3_land_m2, 1.0)
        td_rings = teardowns["couronne"].to_numpy()
        td_prom = teardowns["sitadel_is_promoter_project"].fill_null(False).to_numpy()

        def _td_stats(m_arr: np.ndarray) -> dict[str, Any]:
            if m_arr.sum() < 10:
                return {"n": int(m_arr.sum())}
            r = ratios[m_arr]
            obs = obs_td_m2[m_arr]
            prd = pred_m3_land_m2[m_arr]
            return {
                "n": int(m_arr.sum()),
                "median_obs_m2": round(float(np.median(obs)), 1),
                "median_m3_pred_m2": round(float(np.median(prd)), 1),
                "median_ratio_obs_to_m3": round(float(np.median(r)), 3),
                "corr_log": round(float(np.corrcoef(np.log(obs), np.log(prd))[0, 1]), 3),
                "iaao": compute_iaao_metrics(obs, prd),
            }

        teardown_res["all"] = _td_stats(np.ones(len(ratios), dtype=bool))
        teardown_res["petite_couronne"] = _td_stats(td_rings == "petite_couronne")
        teardown_res["grande_couronne"] = _td_stats(td_rings == "grande_couronne")
        teardown_res["promoter_teardowns"] = _td_stats(td_prom)
        teardown_res["non_promoter_teardowns"] = _td_stats(~td_prom)

        # Save lightweight array for plotting
        teardown_res["_plot_obs_m2"] = obs_td_m2
        teardown_res["_plot_pred_m2"] = pred_m3_land_m2
        teardown_res["_plot_rings"] = td_rings
        teardown_res["_plot_prom"] = td_prom

    return {
        "cama_ablation": cama_results,
        "sitadel_tab_diagnostic": tab_diag,
        "teardown_validation": teardown_res,
    }


# ---------------------------------------------------------------------------
# PART 2: Honest Partial Decomposition of Land Rent ("What is Land Made Of?")
# ---------------------------------------------------------------------------


def _build_4_block_matrices(
    df: pl.DataFrame,
    include_lot_area_in_plu: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Construct 4 strictly disjoint feature blocks for land-rent decomposition.

    B1_transit:   IDFM GTFS peak travel times to Châtelet & La Défense, peak rail frequency, Euclidean rail/CBD
    B2_plu:       PLU zoning dummies + BDNB local/zone FAR & height buildability (+ lot area for TAB)
    B3_env_noise: DGAC Airport PEB, IGN motorways & rivers, flood/clay hazards, altitude, ABF heritage
    B4_people:    DEPP public middle-school IPS (nearest + IDW3 + SD), private school option, Filosofi 200 m social mix
    """
    n = df.height

    # --- B1: Transit & Job Accessibility ---
    t_chat = df["transit_chatelet_min"].fill_null(60.0).to_numpy()
    t_ladef = df["transit_ladefense_min"].fill_null(70.0).to_numpy()
    t_best = df["transit_best_cbd_min"].fill_null(60.0).to_numpy()
    b1_cols = [
        ("transit_best_cbd_min", t_best),
        ("log_transit_best_cbd", np.log(np.maximum(t_best, 2.0))),
        ("transit_chatelet_min", t_chat),
        ("transit_ladefense_min", t_ladef),
        ("log_dist_rail_heavy", np.log1p(np.maximum(df["dist_rail_heavy_m"].fill_null(5000.0).to_numpy(), 0.0))),
        ("log_dist_metro", np.log1p(np.maximum(df["dist_metro_m"].fill_null(20000.0).to_numpy(), 0.0))),
        ("log_peak_rail_freq_1km", np.log1p(np.maximum(df["peak_rail_freq_1km"].fill_null(0.0).to_numpy(), 0.0))),
        ("dist_cbd_km", df["dist_cbd_km"].fill_null(30.0).to_numpy()),
        ("log_dist_cbd", np.log1p(np.maximum(df["dist_cbd_km"].fill_null(30.0).to_numpy(), 0.0))),
    ]

    # --- B2: PLU Zoning & Buildability ---
    plu_z = df["plu_typezone"].fill_null("M").to_list()
    b2_cols = [
        ("plu_U", np.array([1.0 if v == "U" else 0.0 for v in plu_z])),
        ("plu_AUc", np.array([1.0 if v == "AUc" else 0.0 for v in plu_z])),
        ("plu_AUs", np.array([1.0 if v == "AUs" else 0.0 for v in plu_z])),
        ("plu_A", np.array([1.0 if v == "A" else 0.0 for v in plu_z])),
        ("plu_N", np.array([1.0 if v == "N" else 0.0 for v in plu_z])),
        ("log_local250_far_p90", np.log1p(np.maximum(df["local250_far_p90"].fill_null(0.4).to_numpy(), 0.0))),
        ("log_local250_hauteur_p90", np.log1p(np.maximum(df["local250_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0))),
        ("local250_ces_p90", df["local250_ces_p90"].fill_null(0.25).to_numpy()),
        ("log_pluzone_far_p90", np.log1p(np.maximum(df["pluzone_far_p90"].fill_null(0.4).to_numpy(), 0.0))),
        ("log_pluzone_hauteur_p90", np.log1p(np.maximum(df["pluzone_hauteur_p90"].fill_null(7.0).to_numpy(), 0.0))),
    ]
    if include_lot_area_in_plu and "surface_terrain_dvf" in df.columns:
        b2_cols.append(("log_lot_area", np.log(np.maximum(df["surface_terrain_dvf"].fill_null(500.0).to_numpy(), 20.0))))

    # --- B3: Physical Environment, Noise & Heritage ---
    inond = (
        df["risque_inondation_debord"].fill_null("").cast(pl.Utf8).str.to_lowercase().str.contains("oui|fort|moyen|faible")
        .cast(pl.Float64)
        .to_numpy()
        if "risque_inondation_debord" in df.columns
        else np.zeros(n)
    )
    argile = (
        df["risque_argile"].fill_null("").cast(pl.Utf8).str.to_lowercase().str.contains("fort|moyen")
        .cast(pl.Float64)
        .to_numpy()
        if "risque_argile" in df.columns
        else np.zeros(n)
    )
    abf = (
        df["bdnb_contrainte_abf"].fill_null(False).cast(pl.Float64).to_numpy()
        if "bdnb_contrainte_abf" in df.columns
        else np.zeros(n)
    )
    dist_hw = np.maximum(df["dist_highway_m"].fill_null(2000.0).to_numpy(), 1.0)
    dist_riv = np.maximum(df["dist_river_m"].fill_null(2000.0).to_numpy(), 1.0)
    b3_cols = [
        ("in_peb_major_airport", df["in_peb_major_airport"].fill_null(0.0).to_numpy()),
        ("in_peb_airport", df["in_peb_airport"].fill_null(0.0).to_numpy()),
        ("near_highway_200m", (dist_hw <= 200.0).astype(np.float64)),
        ("log_dist_highway", np.log1p(dist_hw)),
        ("near_river_300m", (dist_riv <= 300.0).astype(np.float64)),
        ("log_dist_river", np.log1p(dist_riv)),
        ("risque_inondation", inond),
        ("risque_argile", argile),
        ("bdnb_altitude_m", df["bdnb_altitude_m"].fill_null(80.0).to_numpy()),
        ("contrainte_abf", abf),
        ("log_dist_monument", np.log1p(np.maximum(df["distance_monument_historique"].fill_null(2000.0).to_numpy(), 0.0))),
    ]

    # --- B4: "The People" (School IPS + Filosofi Neighborhood Social Composition) ---
    ips_near = df["ips_college_public_nearest"].fill_null(105.0).to_numpy()
    ips_idw3 = df["ips_college_public_idw3"].fill_null(105.0).to_numpy()
    ips_sd = df["ips_college_public_sd"].fill_null(30.0).to_numpy()
    rev = np.maximum(df["filo_rev_moy_ind"].fill_null(24000.0).to_numpy(), 5000.0)
    pauv = df["filo_part_pauv"].fill_null(0.10).to_numpy()
    log_soc = df["filo_part_log_soc"].fill_null(0.15).to_numpy()
    prop = df["filo_part_prop"].fill_null(0.60).to_numpy()
    qpv = df["bdnb_is_qpv"].fill_null(False).cast(pl.Float64).to_numpy() if "bdnb_is_qpv" in df.columns else np.zeros(n)

    b4_cols = [
        ("ips_college_public_nearest", ips_near),
        ("ips_college_public_idw3", ips_idw3),
        ("ips_college_public_sd", ips_sd),
        ("log_n_colleges_prives_3km", np.log1p(np.maximum(df["n_colleges_prives_3km"].fill_null(0.0).to_numpy(), 0.0))),
        ("log_filo_rev_moy_ind", np.log(rev)),
        ("filo_part_pauv", pauv),
        ("filo_part_log_soc", log_soc),
        ("filo_part_prop", prop),
        ("bdnb_is_qpv", qpv),
    ]

    blocks_raw = {
        "B1_transit": b1_cols,
        "B2_plu": b2_cols,
        "B3_env_noise": b3_cols,
        "B4_people": b4_cols,
    }
    matrices = {k: np.column_stack([arr for _, arr in cols]) for k, cols in blocks_raw.items()}
    names = {k: [nm for nm, _ in cols] for k, cols in blocks_raw.items()}
    return matrices, names


def _run_subset_decomp(
    df: pl.DataFrame,
    y: np.ndarray,
    include_lot_area: bool = False,
    weights: np.ndarray | None = None,
    run_nonlinear_gbdt: bool = False,
    folds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run exact 16-subset OLS (and optional nonlinear CV-GBDT) Shapley-Owen decomposition."""
    block_names = ["B1_transit", "B2_plu", "B3_env_noise", "B4_people"]
    mats, _ = _build_4_block_matrices(df, include_lot_area_in_plu=include_lot_area)

    subset_r2_ols: dict[frozenset[str], float] = {frozenset(): 0.0}
    subset_r2_gbdt: dict[frozenset[str], float] = {frozenset(): 0.0}

    for r in range(1, len(block_names) + 1):
        for comb in itertools.combinations(block_names, r):
            key = frozenset(comb)
            X_sub = np.hstack([mats[b] for b in comb])
            subset_r2_ols[key] = _ols_r2(X_sub, y, weights=weights)
            if run_nonlinear_gbdt and folds is not None:
                subset_r2_gbdt[key] = _cv_gbdt_r2(X_sub, y, folds)

    res: dict[str, Any] = {
        "n_obs": df.height,
        "ols": compute_exact_shapley_decomposition(subset_r2_ols, block_names),
    }
    if run_nonlinear_gbdt and folds is not None:
        res["gbdt_cv"] = compute_exact_shapley_decomposition(subset_r2_gbdt, block_names)
    return res


def _estimate_conditional_elasticities(
    df: pl.DataFrame,
    y: np.ndarray,
    group_col: str = "code_commune",
    with_commune_fe: bool = False,
) -> dict[str, Any]:
    """Estimate interpretable conditional semi-elasticities with commune-clustered SEs.

    Key parameters reported:
    - +10 pts of public middle-school IPS (`ips_10pt`)
    - +10% neighborhood median income (`log_rev`)
    - +10 min GTFS transit time to best CBD (`transit_10min`)
    - Airport PEB major (Orly/CDG/Le Bourget) (`in_peb_major`)
    - Within 200 m of motorway (`near_hw_200m`)
    - Within 300 m of major river (`near_riv_300m`)
    - Flood risk (`risque_inond`)
    - ABF heritage constraint (`abf`)
    - +1 log unit of local 250 m FAR (`log_far`)
    """
    inond = (
        df["risque_inondation_debord"].fill_null("").cast(pl.Utf8).str.to_lowercase().str.contains("oui|fort|moyen|faible")
        .cast(pl.Float64)
        .to_numpy()
        if "risque_inondation_debord" in df.columns
        else np.zeros(df.height)
    )
    abf = (
        df["bdnb_contrainte_abf"].fill_null(False).cast(pl.Float64).to_numpy()
        if "bdnb_contrainte_abf" in df.columns
        else np.zeros(df.height)
    )
    plu_u = (df["plu_typezone"].fill_null("") == "U").cast(pl.Float64).to_numpy()

    var_dict = {
        "ips_public_per_10pt": df["ips_college_public_idw3"].fill_null(105.0).to_numpy() / 10.0,
        "log_filo_income": np.log(np.maximum(df["filo_rev_moy_ind"].fill_null(24000.0).to_numpy(), 5000.0)),
        "filo_part_log_soc": df["filo_part_log_soc"].fill_null(0.15).to_numpy(),
        "transit_best_per_10min": df["transit_best_cbd_min"].fill_null(60.0).to_numpy() / 10.0,
        "log_peak_rail_freq_1km": np.log1p(np.maximum(df["peak_rail_freq_1km"].fill_null(0.0).to_numpy(), 0.0)),
        "log_local250_far_p90": np.log1p(np.maximum(df["local250_far_p90"].fill_null(0.4).to_numpy(), 0.0)),
        "plu_is_U": plu_u,
        "in_peb_major_airport": df["in_peb_major_airport"].fill_null(0.0).to_numpy(),
        "near_highway_200m": (df["dist_highway_m"].fill_null(2000.0).to_numpy() <= 200.0).astype(np.float64),
        "near_river_300m": (df["dist_river_m"].fill_null(2000.0).to_numpy() <= 300.0).astype(np.float64),
        "risque_inondation": inond,
        "contrainte_abf": abf,
    }
    if "surface_terrain_dvf" in df.columns:
        var_dict["log_lot_area"] = np.log(np.maximum(df["surface_terrain_dvf"].fill_null(500.0).to_numpy(), 20.0))

    col_names = list(var_dict.keys())
    X = np.column_stack([var_dict[c] for c in col_names])
    groups = df[group_col].fill_null("UNK").to_numpy()

    y_use = y.copy()
    X_use = X.copy()
    if with_commune_fe:
        # Exact Frisch-Waugh-Lovell within-commune demeaning
        # Keep communes with >= 5 obs
        _uniq, inv, cnts = np.unique(groups, return_inverse=True, return_counts=True)
        keep = cnts[inv] >= 5
        y_use = y_use[keep]
        X_use = X_use[keep]
        groups = groups[keep]
        _uniq2, inv2, cnts2 = np.unique(groups, return_inverse=True, return_counts=True)
        y_means = np.bincount(inv2, weights=y_use) / cnts2
        y_use = y_use - y_means[inv2]
        for j in range(X_use.shape[1]):
            x_means = np.bincount(inv2, weights=X_use[:, j]) / cnts2
            X_use[:, j] = X_use[:, j] - x_means[inv2]

    # Filter constant columns after demeaning
    keep_cols = np.std(X_use, axis=0) > 1e-8
    col_names_k = [c for c, ok in zip(col_names, keep_cols, strict=False) if ok]
    X_k = X_use[:, keep_cols]
    design = X_k if with_commune_fe else sm.add_constant(X_k)

    ols = sm.OLS(y_use, design).fit(cov_type="cluster", cov_kwds={"groups": groups})
    offset = 0 if with_commune_fe else 1

    out: dict[str, Any] = {
        "n_obs": len(y_use),
        "n_clusters": len(np.unique(groups)),
        "r2": round(float(ols.rsquared), 4),
        "params": {},
    }
    for j, cname in enumerate(col_names_k):
        b = float(ols.params[j + offset])
        se = float(ols.bse[j + offset])
        tval = float(ols.tvalues[j + offset])
        out["params"][cname] = {
            "coef": round(b, 4),
            "se": round(se, 4),
            "t": round(tval, 2),
            "pct_effect": round(100.0 * (np.exp(b) - 1.0), 2),
        }
    return out


def run_land_rent_decomposition(
    tabs_p5: pl.DataFrame,
    grid_land_field_p5: pl.DataFrame,
) -> dict[str, Any]:
    """Run Stage-2 partial land-rent decomposition on BOTH pure TAB & the full IDF land field."""
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # SAMPLE A: Pure Bare-Land Transactions (TAB, zero structure noise!)
    # ------------------------------------------------------------------
    tab_clean = tabs_p5.filter(
        pl.col("prix_m2_terrain").is_not_null()
        & (pl.col("prix_m2_terrain").is_between(5.0, 20000.0))
        & pl.col("filo_rev_moy_ind").is_not_null()
        & pl.col("ips_college_public_idw3").is_not_null()
    )
    y_tab_raw = np.log(tab_clean["prix_m2_terrain"].to_numpy())
    q_tab = (tab_clean["annee"].cast(pl.Utf8) + "Q" + tab_clean["trimestre"].cast(pl.Utf8)).to_numpy()
    y_tab = _remove_quarter_fe(y_tab_raw, q_tab)
    folds_tab = _assign_1km_folds(tab_clean)

    logger.info("Running 4-block Shapley-Owen decomposition on Pure Bare Land (TAB, N=%d)...", tab_clean.height)
    results["pure_tab_all_idf"] = _run_subset_decomp(
        tab_clean, y_tab, include_lot_area=True, run_nonlinear_gbdt=True, folds=folds_tab
    )
    results["pure_tab_elasticities_pooled"] = _estimate_conditional_elasticities(tab_clean, y_tab, with_commune_fe=False)
    results["pure_tab_elasticities_within_commune"] = _estimate_conditional_elasticities(tab_clean, y_tab, with_commune_fe=True)

    # Ring breakdown on TAB (OLS exact Shapley-Owen)
    for ring in ["petite_couronne", "grande_couronne"]:
        sub = tab_clean.filter(pl.col("couronne") == ring)
        if sub.height >= 500:
            y_sub = _remove_quarter_fe(
                np.log(sub["prix_m2_terrain"].to_numpy()),
                (sub["annee"].cast(pl.Utf8) + "Q" + sub["trimestre"].cast(pl.Utf8)).to_numpy(),
            )
            results[f"pure_tab_{ring}"] = _run_subset_decomp(
                sub, y_sub, include_lot_area=True, run_nonlinear_gbdt=False
            )

    # ------------------------------------------------------------------
    # SAMPLE B: Full IDF Residential Bare-Land Field (250 m cells, incl. Paris!)
    # ------------------------------------------------------------------
    field_clean = grid_land_field_p5.filter(
        pl.col("log_p_land_m2").is_finite()
        & pl.col("filo_rev_moy_ind").is_not_null()
        & pl.col("ips_college_public_idw3").is_not_null()
    )
    y_field = field_clean["log_p_land_m2"].to_numpy()
    w_field = np.maximum(field_clean["n_logements"].fill_null(1.0).to_numpy(), 1.0)
    folds_field = ((field_clean["grid_250m_x"].to_numpy() // 4 * 73856093) ^ (field_clean["grid_250m_y"].to_numpy() // 4 * 19349663)) % 5

    logger.info("Running 4-block Shapley-Owen decomposition on Full IDF Land Field (250 m cells, N=%d)...", field_clean.height)
    results["full_idf_field_unweighted"] = _run_subset_decomp(
        field_clean, y_field, include_lot_area=False, weights=None, run_nonlinear_gbdt=True, folds=folds_field
    )
    results["full_idf_field_dwelling_weighted"] = _run_subset_decomp(
        field_clean, y_field, include_lot_area=False, weights=w_field, run_nonlinear_gbdt=False
    )
    results["full_idf_field_elasticities_pooled"] = _estimate_conditional_elasticities(
        field_clean, y_field, with_commune_fe=False
    )
    results["full_idf_field_elasticities_within_commune"] = _estimate_conditional_elasticities(
        field_clean, y_field, with_commune_fe=True
    )

    # Ring breakdown on Full IDF Land Field (Paris vs Petite Couronne vs Grande Couronne!)
    for ring in ["paris", "petite_couronne", "grande_couronne"]:
        sub = field_clean.filter(pl.col("couronne") == ring)
        if sub.height >= 200:
            y_s = sub["log_p_land_m2"].to_numpy()
            w_s = np.maximum(sub["n_logements"].fill_null(1.0).to_numpy(), 1.0)
            results[f"full_idf_field_{ring}"] = _run_subset_decomp(
                sub, y_s, include_lot_area=False, weights=None, run_nonlinear_gbdt=False
            )
            results[f"full_idf_field_{ring}_weighted"] = _run_subset_decomp(
                sub, y_s, include_lot_area=False, weights=w_s, run_nonlinear_gbdt=False
            )

    return results
