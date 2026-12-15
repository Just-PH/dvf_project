"""Few-cluster inference helpers for event-study / DiD designs (Phase 8 revisions).

All functions take regressors that have ALREADY been demeaned for the fixed effects
(Frisch–Waugh–Lovell), so that OLS on (X_dm, y_dm) reproduces the FE estimator.

- ``cluster_ols``: OLS with CR1 cluster-robust covariance (Stata small-sample correction).
- ``wild_cluster_bootstrap``: restricted wild cluster bootstrap-t (WCR, Cameron–Gelbach–Miller 2008)
  with Webb (2014) six-point weights, recommended when the number of clusters is small (< 30).
- ``pretrend_extrapolation``: linear extrapolation of pre-period event-study coefficients
  (the M = 0 / linear-trend case of Rambachan & Roth 2023), with delta-method standard errors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


@dataclass
class ClusterOLS:
    beta: np.ndarray
    vcov: np.ndarray
    n_obs: int
    n_clusters: int

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self.vcov), 0.0))

    @property
    def t(self) -> np.ndarray:
        return self.beta / self.se


def _group_index(groups: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(groups, return_inverse=True)
    return inv, int(inv.max()) + 1


def _cr1_vcov(X: np.ndarray, u: np.ndarray, g_idx: np.ndarray, n_g: int, xtx_inv: np.ndarray) -> np.ndarray:
    n, k = X.shape
    scores = np.zeros((n_g, k))
    np.add.at(scores, g_idx, X * u[:, None])
    meat = scores.T @ scores
    corr = (n_g / (n_g - 1.0)) * ((n - 1.0) / (n - k)) if n_g > 1 else 1.0
    return corr * xtx_inv @ meat @ xtx_inv


def cluster_ols(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> ClusterOLS:
    """OLS with CR1 cluster-robust covariance."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g_idx, n_g = _group_index(np.asarray(groups))
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    u = y - X @ beta
    return ClusterOLS(beta=beta, vcov=_cr1_vcov(X, u, g_idx, n_g, xtx_inv), n_obs=len(y), n_clusters=n_g)


def wild_cluster_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    j: int,
    n_boot: int = 9999,
    seed: int = 0,
) -> dict[str, float]:
    """Restricted wild cluster bootstrap-t p-value for H0: beta_j = 0 (Webb weights)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g_idx, n_g = _group_index(np.asarray(groups))
    xtx_inv = np.linalg.pinv(X.T @ X)
    full = cluster_ols(X, y, groups)
    t_obs = float(full.t[j])

    # Restricted fit (impose beta_j = 0)
    X_r = np.delete(X, j, axis=1)
    b_r = np.linalg.lstsq(X_r, y, rcond=None)[0]
    fit_r = X_r @ b_r
    u_r = y - fit_r

    rng = np.random.default_rng(seed)
    n, k = X.shape
    corr = (n_g / (n_g - 1.0)) * ((n - 1.0) / (n - k))
    # Pre-compute per-cluster pieces so each draw costs O(G k^2)
    a = xtx_inv @ X.T  # k x n ; beta* = a @ y*
    t_star = np.empty(n_boot)
    for b in range(n_boot):
        w = _WEBB[rng.integers(0, 6, n_g)][g_idx]
        y_b = fit_r + u_r * w
        beta_b = a @ y_b
        u_b = y_b - X @ beta_b
        scores = np.zeros((n_g, k))
        np.add.at(scores, g_idx, X * u_b[:, None])
        v_jj = corr * float(xtx_inv[j] @ (scores.T @ scores) @ xtx_inv[:, j])
        t_star[b] = beta_b[j] / np.sqrt(max(v_jj, 1e-300))
    p = float(np.mean(np.abs(t_star) >= abs(t_obs)))
    return {"t_cr1": round(t_obs, 3), "p_wild": round(p, 4), "n_clusters": n_g, "n_boot": n_boot}


def pretrend_extrapolation(
    ks: list[int],
    coefs: np.ndarray,
    vcov: np.ndarray,
    pre_ks: list[int],
    post_ks: list[int],
    ref_k: int,
) -> dict[str, float]:
    """Average post-period deviation from a linear trend fitted on pre-period event-study coefs.

    ``ks``/``coefs``/``vcov`` describe the estimated (non-reference) event-time coefficients.
    The reference period ``ref_k`` has coefficient 0 by normalisation and is included in the fit.
    Returns the estimate and a delta-method SE (the estimate is linear in ``coefs``).
    """
    k_index = {k: i for i, k in enumerate(ks)}
    m = len(ks)
    pre_all = sorted(set(pre_ks) | {ref_k})
    # Selection matrices: coefficient vector including the reference (zero) row
    xs = np.array(pre_all, dtype=np.float64)
    design = np.column_stack([np.ones_like(xs), xs])
    proj = np.linalg.pinv(design)  # 2 x len(pre_all): (a, b) = proj @ c_pre
    s_pre = np.zeros((len(pre_all), m))
    for r, k in enumerate(pre_all):
        if k != ref_k:
            s_pre[r, k_index[k]] = 1.0
    # weight vector w such that estimate = w @ coefs
    w = np.zeros(m)
    for k in post_ks:
        w[k_index[k]] += 1.0 / len(post_ks)
        trend_row = np.array([1.0, float(k)]) @ proj @ s_pre
        w -= trend_row / len(post_ks)
    est = float(w @ coefs)
    se = float(np.sqrt(max(w @ vcov @ w, 0.0)))
    slope = float((proj @ s_pre @ coefs)[1])
    return {"estimate": est, "se": se, "t": est / se if se > 0 else float("nan"), "pre_slope_per_year": slope}
