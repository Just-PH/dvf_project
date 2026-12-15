"""Synthetic ground-truth recovery tests for Phase 1 M1 & M2 econometric models."""

from __future__ import annotations

import numpy as np
import polars as pl

from lvt_idf.models.phase1_baselines import (
    M1ResidualSpatialModel,
    M2BuildersModel,
    compute_iaao_metrics,
)


def _make_synthetic_market(n_houses: int = 800, n_tabs: int = 200) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate a synthetic housing + bare-land market with known true land value & structure cost."""
    rng = np.random.default_rng(123)
    n = n_houses + n_tabs
    x = rng.uniform(620_000, 680_000, n)
    y = rng.uniform(6_830_000, 6_890_000, n)
    dist_cbd = np.hypot(x - 652_000, y - 6_862_000) / 1000.0
    annee = rng.choice([2018, 2020, 2022], size=n)
    bt01 = np.where(annee == 2018, 0.94, np.where(annee == 2020, 1.0, 1.16))
    s_land = rng.uniform(250.0, 1200.0, n)
    s_bati = rng.uniform(70.0, 180.0, n)
    dpe = rng.choice(["B", "D", "F"], size=n)
    age_yr = rng.choice([1930.0, 1970.0, 2000.0, 2018.0], size=n)
    plu = rng.choice(["U", "AUc", "A"], size=n, p=[0.8, 0.1, 0.1])

    # True land value: smooth spatial gradient * (S_land/500)^0.70 * zoning factor
    z_mult = np.where(plu == "U", 1.0, np.where(plu == "AUc", 0.8, 0.5))
    p_l_ref500 = 250_000.0 * np.exp(-0.04 * dist_cbd) * z_mult
    v_l_true = p_l_ref500 * ((s_land / 500.0) ** 0.70)

    # True structure value: c_2020 = 2000 €/m², DPE B = +10%, F = -15%
    dpe_mult = np.where(dpe == "B", 1.10, np.where(dpe == "F", 0.85, 1.0))
    v_b_true = 2000.0 * bt01 * s_bati * dpe_mult

    noise = np.exp(rng.normal(0.0, 0.04, n))
    is_house = np.arange(n) < n_houses
    price = np.where(is_house, (v_l_true + v_b_true) * noise, v_l_true * noise)

    df = pl.DataFrame(
        {
            "x_l93": x,
            "y_l93": y,
            "dist_cbd_km": dist_cbd,
            "annee": annee,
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
            "true_vl": v_l_true,
        }
    )
    return df.head(n_houses), df.tail(n_tabs)


def test_m2_builders_model_recovers_bare_land_and_dpe_on_synthetic_data():
    houses, tabs = _make_synthetic_market()

    m2 = M2BuildersModel(
        anchor_c_2020=2000.0,
        n_knots=25,
        include_amenities=False,
        maxiter=150,
    ).fit(houses)

    # Check lot-size elasticity recovery (true = 0.70)
    assert 0.55 <= m2.gamma_ <= 0.85

    # Check DPE recovery (true: B > 0 > F)
    betas = m2.building_coefficients()
    assert betas["dpe_B"] > 0.03
    assert betas["dpe_F"] < -0.05

    # Check blind bare land value recovery on held-out TAB
    pred_tab = m2.predict_land_value(tabs)
    metrics = compute_iaao_metrics(tabs["valeur_fonciere"].to_numpy(), pred_tab)
    assert 0.90 <= metrics["median_ratio"] <= 1.10
    assert metrics["mdape_pct"] < 12.0


def test_m1_residual_model_runs_cleanly():
    houses, tabs = _make_synthetic_market()
    m1 = M1ResidualSpatialModel(
        c_2020=2000.0,
        depreciation_mode="none",
        n_knots=25,
        include_amenities=False,
    ).fit(houses)
    pred = m1.predict_land_value(tabs)
    metrics = compute_iaao_metrics(tabs["valeur_fonciere"].to_numpy(), pred)
    assert 0.85 <= metrics["median_ratio"] <= 1.15
    assert metrics["mdape_pct"] < 15.0
