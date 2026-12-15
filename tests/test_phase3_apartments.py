"""Synthetic ground-truth tests for Phase 3 ApartmentBuilderModel and LVT capitalization solver."""

from __future__ import annotations

import numpy as np
import polars as pl

from lvt_idf.analysis.phase3_lvt_simulation import _solve_post_cap_rate
from lvt_idf.models.phase3_apartments import ApartmentBuilderModel


def test_apartment_builder_model_recovers_charge_fonciere_and_dpe():
    rng = np.random.default_rng(99)
    n = 900
    x = rng.uniform(645_000, 660_000, n)
    y = rng.uniform(6_855_000, 6_870_000, n)
    dist_cbd = np.hypot(x - 652_000, y - 6_862_000) / 1000.0
    annee = rng.choice([2019, 2020, 2023], size=n)
    trimestre = rng.choice([1, 2, 3, 4], size=n)
    bt01 = np.where(annee == 2023, 1.24, 1.0)
    sb = rng.uniform(25.0, 120.0, n)
    dpe = rng.choice(["B", "D", "G"], size=n)
    age_yr = rng.choice([1900.0, 1970.0, 2000.0], size=n)

    cf_true = 6000.0 * np.exp(-0.08 * dist_cbd)
    st_true = 2400.0 * bt01 * np.where(dpe == "G", 0.80, np.where(dpe == "B", 1.06, 1.0))
    noise = np.exp(rng.normal(0.0, 0.04, n))
    p_m2 = (cf_true + st_true) * noise

    df = pl.DataFrame(
        {
            "x_l93": x,
            "y_l93": y,
            "dist_cbd_km": dist_cbd,
            "annee": annee,
            "trimestre": trimestre,
            "couronne": np.where(dist_cbd < 5.0, "paris", "petite_couronne"),
            "fr_mortgage_lag4m_c2020": np.where(annee == 2023, 2.0, 0.0),
            "bt01_idx_2020": bt01,
            "surface_bati_appartement": sb,
            "nb_pieces": np.clip(np.round(sb / 22.0), 1, 6).astype(int),
            "bdnb_nb_niveau": np.full(n, 6.0),
            "has_dependance": np.zeros(n, dtype=bool),
            "is_mono_parcelle": np.ones(n, dtype=bool),
            "compacite": np.full(n, 0.8),
            "annee_construction_best": age_yr,
            "bdnb_mat_mur": np.full(n, "PIERRE"),
            "bdnb_bati_patrimonial": np.zeros(n, dtype=bool),
            "dpe_classe_clean": dpe,
            "plu_typezone": np.full(n, "U"),
            "prix_m2_bati": p_m2,
        }
    )

    m = ApartmentBuilderModel(
        anchor_c_coll_2020=2400.0,
        n_knots_macro=15,
        n_knots_local=25,
        maxiter=150,
    ).fit(df)

    cf_pred = m.predict_charge_fonciere_m2(df)
    ratio = np.median(cf_pred / cf_true)
    assert 0.90 <= ratio <= 1.10
    betas = m.building_coefficients()
    assert betas["dpe_G"] < -0.10


def test_lvt_capitalization_solver_monotonic():
    rates = _solve_post_cap_rate(target_rev=10e9, total_vl_pre=1000e9, eta_mir=-0.05, r_eff=0.035)
    # Static rate = 1.00%; post-cap empirical > static; perpetuity > empirical
    assert abs(rates["tau_static_pct"] - 1.0) < 1e-6
    assert rates["tau_post_cap_perpetuity_pct"] > rates["tau_post_cap_empirical_pct"] > rates["tau_static_pct"]
