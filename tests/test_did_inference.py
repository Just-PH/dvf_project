"""Unit tests for few-cluster DiD inference helpers."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from lvt_idf.analysis.did_inference import (
    cluster_ols,
    pretrend_extrapolation,
    wild_cluster_bootstrap,
)


def _sim(beta1: float, n_g: int = 20, n_per: int = 60, seed: int = 1):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_g), n_per)
    x = rng.normal(size=g.size) + rng.normal(size=n_g)[g]
    z = rng.normal(size=g.size)
    y = beta1 * x + 0.5 * z + rng.normal(size=n_g)[g] + rng.normal(size=g.size)
    return np.column_stack([x, z]), y, g


def test_cluster_ols_matches_statsmodels_cr1():
    X, y, g = _sim(0.3)
    res = cluster_ols(X, y, g)
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    np.testing.assert_allclose(res.beta, ref.params, rtol=1e-10)
    np.testing.assert_allclose(res.se, ref.bse, rtol=1e-6)


def test_wild_bootstrap_rejects_large_effect_and_not_null():
    X, y, g = _sim(0.6, seed=3)
    assert wild_cluster_bootstrap(X, y, g, j=0, n_boot=999)["p_wild"] < 0.01
    X0, y0, g0 = _sim(0.0, seed=4)
    assert wild_cluster_bootstrap(X0, y0, g0, j=0, n_boot=999)["p_wild"] > 0.05


def test_pretrend_extrapolation_removes_pure_linear_trend():
    # Event-study coefs follow an exact linear trend 0.01*(k+4) with no treatment effect
    ks = [-6, -5, -3, -2, -1, 0, 1, 2, 3]
    coefs = np.array([0.01 * (k + 4) for k in ks])
    out = pretrend_extrapolation(ks, coefs, np.eye(len(ks)) * 1e-4, pre_ks=[-6, -5, -3, -2, -1], post_ks=[0, 1, 2, 3], ref_k=-4)
    assert abs(out["estimate"]) < 1e-12
    assert abs(out["pre_slope_per_year"] - 0.01) < 1e-12
    # Adding a level shift of +0.05 after opening is recovered exactly
    coefs2 = coefs + np.array([0.05 if k >= 0 else 0.0 for k in ks])
    out2 = pretrend_extrapolation(ks, coefs2, np.eye(len(ks)) * 1e-4, pre_ks=[-6, -5, -3, -2, -1], post_ks=[0, 1, 2, 3], ref_k=-4)
    assert abs(out2["estimate"] - 0.05) < 1e-12
