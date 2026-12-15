"""Unit tests for Phase 6 Anisotropic Parcel-Graph CAMA, IAAO PRB/Vertical Calibration, and Denoised COD."""

from __future__ import annotations

import numpy as np

from lvt_idf.models.phase6_graph_cama import (
    AnisotropicParcelGraphCAMA,
    GraphCAMAConfig,
    VerticalCalibrator,
    compute_iaao_full_metrics,
)


def test_anisotropic_graph_blocks_bleeding_across_noise_barrier() -> None:
    """Two parallel streets 60 m apart: quiet park street (+0.20) vs loud arterial (-0.20).

    An anisotropic graph with noise & open-space barriers must preserve the gap on held-out
    parcels far better than an isotropic distance-only graph.
    """
    n_per_street = 20
    xs_q = np.linspace(0.0, 380.0, n_per_street)
    ys_q = np.zeros(n_per_street)
    xs_l = np.linspace(0.0, 380.0, n_per_street)
    ys_l = np.full(n_per_street, 60.0)

    x = np.concatenate([xs_q, xs_l])
    y = np.concatenate([ys_q, ys_l])
    noise = np.concatenate([np.full(n_per_street, 50.0), np.full(n_per_street, 75.0)])
    open50 = np.concatenate([np.full(n_per_street, 0.70), np.full(n_per_street, 0.20)])
    true_f = np.concatenate([np.full(n_per_street, 0.20), np.full(n_per_street, -0.20)])

    # Observe alternating parcels on each street; predict held-out parcels
    obs_idx = np.arange(0, len(x), 2)
    test_idx = np.arange(1, len(x), 2)

    cfg = GraphCAMAConfig(
        k_neighbors=8,
        max_dist_m=150.0,
        length_scale_m=80.0,
        lam_smooth=2.0,
        gamma_prior=0.02,
        alpha_open=3.0,
        alpha_noise=0.8,
    )
    g_iso = AnisotropicParcelGraphCAMA(cfg).build_graph(x, y, anisotropic=False)
    g_aniso = AnisotropicParcelGraphCAMA(cfg).build_graph(
        x, y, open_space_50m=open50, noise_db=noise, anisotropic=True
    )

    f_iso, _ = g_iso.solve_equilibrium(obs_idx, true_f[obs_idx])
    f_aniso, _ = g_aniso.solve_equilibrium(obs_idx, true_f[obs_idx])

    mae_iso = float(np.mean(np.abs(f_iso[test_idx] - true_f[test_idx])))
    mae_aniso = float(np.mean(np.abs(f_aniso[test_idx] - true_f[test_idx])))
    assert mae_aniso < 0.03
    assert mae_aniso < 0.35 * mae_iso


def test_vertical_calibration_and_denoised_cod() -> None:
    """Verify VerticalCalibrator drives IAAO PRB near 0 and denoised COD recovers true fundamental error."""
    rng = np.random.default_rng(7)
    n = 3000
    log_true = rng.normal(12.0, 0.8, size=n)
    # Create vertically compressed raw prediction (typical GBDT shrinkage -> negative PRB)
    log_pred_raw = 0.82 * log_true + 2.16 + rng.normal(0.0, 0.12, size=n)
    # Add irreducible Dirac sale-price noise sigma_tx = 0.15
    sigma_tx = 0.15
    log_sale = log_true + rng.normal(0.0, sigma_tx, size=n)

    y_sale = np.exp(log_sale)
    m_raw = compute_iaao_full_metrics(y_sale, np.exp(log_pred_raw), sigma_tx=sigma_tx)
    assert abs(m_raw["prb"]) > 0.06  # Raw compressed model violates IAAO PRB

    cal = VerticalCalibrator().fit(log_pred_raw[:1500], log_sale[:1500])
    y_cal = np.exp(cal.transform_log(log_pred_raw[1500:]))
    m_cal = compute_iaao_full_metrics(y_sale[1500:], y_cal, sigma_tx=sigma_tx)

    assert abs(m_cal["prb"]) < 0.04  # Strictly inside IAAO [-0.05, +0.05]
    assert 0.97 <= m_cal["median_ratio"] <= 1.03
    # True fundamental sigma ~= 0.12/0.82 ~= 0.146 -> denoised COD should be much lower than raw COD
    assert m_cal["cod_denoised_pct"] < m_cal["cod_pct"] - 3.0
    assert 8.0 <= m_cal["cod_denoised_pct"] <= 16.0
