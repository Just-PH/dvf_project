"""Synthetic ground-truth tests for Phase 2 M3JointLandModel and Spatial Conformal Prediction."""

from __future__ import annotations

import numpy as np
import polars as pl

from lvt_idf.models.phase1_baselines import compute_iaao_metrics
from lvt_idf.models.phase2_joint import (
    M3JointLandModel,
    compute_spatial_conformal_intervals,
)


def _make_synthetic_joint_market(n_houses: int = 800, n_tabs: int = 250) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(77)
    n = n_houses + n_tabs
    x = rng.uniform(620_000, 680_000, n)
    y = rng.uniform(6_830_000, 6_890_000, n)
    dist_cbd = np.hypot(x - 652_000, y - 6_862_000) / 1000.0
    annee = rng.choice([2019, 2020, 2023], size=n)
    trimestre = rng.choice([1, 2, 3, 4], size=n)
    rate_c = np.where(annee == 2019, 0.0, np.where(annee == 2020, 0.0, 2.2))
    bt01 = np.where(annee == 2019, 0.98, np.where(annee == 2020, 1.0, 1.24))
    couronne = np.where(dist_cbd < 18.0, "petite_couronne", "grande_couronne")

    s_land = rng.uniform(200.0, 1500.0, n)
    s_bati = rng.uniform(75.0, 175.0, n)
    dpe = rng.choice(["B", "D", "F"], size=n)
    age_yr = rng.choice([1930.0, 1975.0, 2002.0], size=n)
    plu = rng.choice(["U", "AUc", "N"], size=n, p=[0.8, 0.1, 0.1])

    # True land value reacts negatively to rate shock (-8% per +1pp)
    v_l_true = (
        280_000.0
        * np.exp(-0.045 * dist_cbd - 0.08 * rate_c)
        * ((s_land / 500.0) ** 0.65)
    )
    v_b_true = 1900.0 * bt01 * s_bati * np.where(dpe == "F", 0.85, 1.0)
    noise = np.exp(rng.normal(0.0, 0.05, n))

    is_house = np.arange(n) < n_houses
    price = np.where(is_house, (v_l_true + v_b_true) * noise, v_l_true * noise)

    df = pl.DataFrame(
        {
            "x_l93": x,
            "y_l93": y,
            "dist_cbd_km": dist_cbd,
            "annee": annee,
            "trimestre": trimestre,
            "couronne": couronne,
            "fr_mortgage_lag4m_c2020": rate_c,
            "fr_mortgage_lag4m": 1.2 + rate_c,
            "bt01_idx_2020": bt01,
            "surface_terrain_dvf": s_land,
            "surface_bati_maison": np.where(is_house, s_bati, 0.0),
            "nb_pieces": np.full(n, 4),
            "has_dependance": np.zeros(n, dtype=bool),
            "is_mono_parcelle": np.ones(n, dtype=bool),
            "compacite": np.full(n, 0.75),
            "annee_construction_best": age_yr,
            "age_bati_vente": annee - age_yr,
            "dpe_classe_clean": dpe,
            "plu_typezone": plu,
            "valeur_fonciere": price,
            "cv_fold": rng.integers(0, 5, size=n),
        }
    )
    return df.head(n_houses), df.tail(n_tabs)


def test_m3_joint_model_and_conformal_intervals():
    houses, tabs = _make_synthetic_joint_market()
    tr_t = tabs.head(180)
    va_t = tabs.tail(70)

    m3 = M3JointLandModel(
        w_tab=0.5,
        reweight_tab_ipw=True,
        prior_c_2020=1900.0,
        n_knots_macro=15,
        n_knots_local=30,
        maxiter=150,
    ).fit(houses, tr_t)

    pred_va = m3.predict_land_value(va_t, as_tab=True)
    metrics = compute_iaao_metrics(va_t["valeur_fonciere"].to_numpy(), pred_va)
    assert 0.90 <= metrics["median_ratio"] <= 1.10
    assert metrics["mdape_pct"] < 10.0
    assert 1500.0 <= m3.c_2020_est_ <= 2300.0

    # Check spatial conformal coverage on synthetic residuals
    conf = compute_spatial_conformal_intervals(
        va_t["valeur_fonciere"].to_numpy(),
        pred_va,
        va_t["cv_fold"].to_numpy(),
        groups=va_t["couronne"].to_numpy(),
    )
    assert 65.0 <= conf["cov_80"]["empirical_coverage_pct"] <= 98.0
    assert conf["cov_90"]["median_mult_factor"] >= conf["cov_80"]["median_mult_factor"]
