"""Phase 6 Core Model: Anisotropic Parcel-Graph Laplacian CAMA ("Calcul Analogique" / GMRF),
IAAO PRB / PRD Vertical Calibration, and Denoised Fundamental COD.

Mathematical formulation ("analog resistor network" on the urban parcel graph):
Given a baseline physical/regulatory log-price prediction m(x_u) (ZERO social covariates),
observed sales inject residual log-potentials r_i = log(y_i) - m(x_i) into their parcel nodes
with temporal freshness weights omega_i = exp(-(t_ref - t_i) / tau_years).

The equilibrium land-residual field f across ALL parcels V (observed and unobserved) solves:
    min_f  sum_u D_obs[u] * (f[u] - r_bar[u])^2
         + lambda * sum_{(u,v) in E} w_uv * (f[u] - f[v])^2
         + gamma * sum_u f[u]^2

which is a strictly Symmetric Positive Definite (SPD) sparse linear system:
    (D_obs + lambda * L_W + gamma * I) f = D_obs * r_bar

Key innovation over isotropic k-NN / smooth RBF (e.g. standard CAMA):
Edge conductances w_uv are **anisotropic** — high between close parcels sharing the same PLU zone,
similar 50 m open-space ("vide autour"), similar street noise (dB), and similar buildability (FAR),
and exponentially damped across PLU boundaries, noise jumps (Rue Monge vs Rue des Arènes), or
open-space jumps (park frontage vs enclosed courtyard).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from sklearn.linear_model import HuberRegressor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Full IAAO Appraisal Metrics (incl. PRB & Denoised Fundamental COD)
# ---------------------------------------------------------------------------


def compute_iaao_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_tx: float | None = None,
) -> dict[str, float]:
    """Compute complete IAAO ratio-study metrics: Med Ratio, MdAPE, COD, PRD, PRB, and Denoised COD."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt = y_true[mask]
    yp = y_pred[mask]
    n = len(yt)
    if n < 5:
        return {"n": float(n)}

    ratios = yp / yt
    med_r = float(np.median(ratios))
    cod_pct = float(100.0 * np.mean(np.abs(ratios - med_r)) / max(med_r, 1e-12))
    mdape_pct = float(100.0 * np.median(np.abs(yp - yt) / yt))

    mean_r = float(np.mean(ratios))
    w_mean_r = float(np.sum(yp) / np.sum(yt))
    prd = float(mean_r / max(w_mean_r, 1e-12))

    # Official IAAO PRB (Price-Related Bias, IAAO Standard on Ratio Studies 2013+)
    # Avoids mechanical upward bias of PRD caused by random Dirac sale-price noise!
    v_proxy = 0.5 * yt + 0.5 * (yp / max(med_r, 1e-12))
    med_v = float(np.median(v_proxy))
    x_prb = np.log2(np.maximum(v_proxy / max(med_v, 1e-12), 1e-6))
    y_prb = (ratios - med_r) / max(med_r, 1e-12)
    # Trim extreme 1% ratio outliers per IAAO standard before PRB slope
    q01, q99 = np.quantile(ratios, [0.01, 0.99])
    keep_prb = (ratios >= q01) & (ratios <= q99)
    if keep_prb.sum() >= 10:
        xk = x_prb[keep_prb]
        yk = y_prb[keep_prb]
        xk_c = xk - np.mean(xk)
        prb = float(np.sum(xk_c * (yk - np.mean(yk))) / max(np.sum(xk_c**2), 1e-12))
    else:
        prb = float("nan")

    # Robust log error dispersion
    log_err = np.log(yp) - np.log(yt)
    med_le = float(np.median(log_err))
    sigma_obs_mad = float(1.4826 * np.median(np.abs(log_err - med_le)))
    q_lo, q_hi = np.quantile(log_err, [0.01, 0.99])
    sigma_obs_trim = float(np.std(log_err[(log_err >= q_lo) & (log_err <= q_hi)]))

    out: dict[str, float] = {
        "n": float(n),
        "median_ratio": round(med_r, 4),
        "mdape_pct": round(mdape_pct, 2),
        "cod_pct": round(cod_pct, 2),
        "prd": round(prd, 4),
        "prb": round(prb, 4),
        "sigma_obs_mad_pct": round(100.0 * sigma_obs_mad, 2),
        "sigma_obs_trim_pct": round(100.0 * sigma_obs_trim, 2),
    }

    if sigma_tx is not None and sigma_tx > 0:
        # Subtract irreducible Dirac transaction variance: Var(err_obs) = Var(err_fundamental) + sigma_tx^2
        sig_fund_mad = float(np.sqrt(max(0.0, sigma_obs_mad**2 - sigma_tx**2)))
        sig_fund_trim = float(np.sqrt(max(0.0, sigma_obs_trim**2 - sigma_tx**2)))
        ratio_scale = sig_fund_trim / max(sigma_obs_trim, 1e-9)
        cod_denoised = cod_pct * ratio_scale
        cod_normal_equiv = 100.0 * np.sqrt(2.0 / np.pi) * sig_fund_mad
        out["sigma_tx_pct"] = round(100.0 * sigma_tx, 2)
        out["sigma_fund_mad_pct"] = round(100.0 * sig_fund_mad, 2)
        out["cod_denoised_pct"] = round(float(cod_denoised), 2)
        out["cod_fund_normal_pct"] = round(float(cod_normal_equiv), 2)

    return out


# ---------------------------------------------------------------------------
# 2. Vertical Equity Calibrator (Fixes Jensen Retransformation / PRB & PRD)
# ---------------------------------------------------------------------------


class VerticalCalibrator:
    """Out-of-fold Huber log-linear calibration removing vertical compression (PRB -> 0, Med Ratio -> 1)."""

    def __init__(self, max_slope_adj: tuple[float, float] = (0.85, 1.25)) -> None:
        self.max_slope_adj = max_slope_adj
        self.a_: float = 0.0
        self.b_: float = 1.0
        self.med_shift_: float = 0.0

    def fit(self, log_pred_oof: np.ndarray, log_y_true: np.ndarray) -> VerticalCalibrator:
        ok = np.isfinite(log_pred_oof) & np.isfinite(log_y_true)
        lp = log_pred_oof[ok]
        ly = log_y_true[ok]
        if len(lp) < 30:
            return self
        huber = HuberRegressor(epsilon=1.35, alpha=1e-2, max_iter=300)
        huber.fit(lp[:, None], ly)
        b = float(np.clip(huber.coef_[0], self.max_slope_adj[0], self.max_slope_adj[1]))
        a = float(np.median(ly - b * lp))
        self.a_ = a
        self.b_ = b
        return self

    def transform_log(self, log_pred: np.ndarray) -> np.ndarray:
        return self.a_ + self.b_ * log_pred

    def transform(self, pred: np.ndarray) -> np.ndarray:
        return np.exp(self.transform_log(np.log(np.maximum(pred, 1.0))))


# ---------------------------------------------------------------------------
# 3. Anisotropic Parcel-Graph Laplacian CAMA ("Calcul Analogique" / GMRF)
# ---------------------------------------------------------------------------


@dataclass
class GraphCAMAConfig:
    k_neighbors: int = 12
    max_dist_m: float = 1500.0
    length_scale_m: float = 250.0
    lam_smooth: float = 1.5
    gamma_prior: float = 0.05
    alpha_plu: float = 2.5       # Barrier across PLU zone transitions (e^-2.5 ~= 0.08)
    alpha_open: float = 2.0      # Barrier across open-space / "vide autour" jumps
    alpha_noise: float = 0.6     # Barrier per 5 dB street noise jump (Rue Monge vs Rue des Arènes!)
    alpha_far: float = 1.0       # Barrier across local FAR buildability jumps
    tau_time_years: float = 4.0  # Exponential time-freshness decay for historical sales


class AnisotropicParcelGraphCAMA:
    """Sparse Anisotropic Graph-Laplacian CAMA solved via preconditioned Conjugate Gradient."""

    def __init__(self, cfg: GraphCAMAConfig | None = None) -> None:
        self.cfg = cfg or GraphCAMAConfig()
        self.W_: sparse.csr_matrix | None = None
        self.L_: sparse.csr_matrix | None = None
        self.n_nodes_: int = 0

    def build_graph(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        plu_code: np.ndarray | None = None,
        open_space_50m: np.ndarray | None = None,
        noise_db: np.ndarray | None = None,
        log_far: np.ndarray | None = None,
        anisotropic: bool = True,
    ) -> AnisotropicParcelGraphCAMA:
        """Construct symmetric sparse conductance matrix W and Graph Laplacian L = D - W."""
        n = len(x_m)
        self.n_nodes_ = n
        pts = np.column_stack([x_m, y_m])
        tree = cKDTree(pts)
        k_q = min(self.cfg.k_neighbors + 1, n)
        dists, idxs = tree.query(pts, k=k_q, distance_upper_bound=self.cfg.max_dist_m)

        # Build directed edges (u -> v) excluding self-loops & out-of-range
        u_list = []
        v_list = []
        w_list = []

        for col in range(1, k_q):
            d = dists[:, col]
            nbr = idxs[:, col]
            valid = np.isfinite(d) & (nbr < n) & (nbr != np.arange(n))
            if not np.any(valid):
                continue
            u = np.nonzero(valid)[0]
            v = nbr[valid]
            dv = d[valid]

            log_w = -dv / max(self.cfg.length_scale_m, 1.0)
            if anisotropic:
                if plu_code is not None and self.cfg.alpha_plu > 0:
                    log_w -= self.cfg.alpha_plu * (plu_code[u] != plu_code[v]).astype(np.float64)
                if open_space_50m is not None and self.cfg.alpha_open > 0:
                    log_w -= self.cfg.alpha_open * np.abs(open_space_50m[u] - open_space_50m[v])
                if noise_db is not None and self.cfg.alpha_noise > 0:
                    log_w -= self.cfg.alpha_noise * (np.abs(noise_db[u] - noise_db[v]) / 5.0)
                if log_far is not None and self.cfg.alpha_far > 0:
                    log_w -= self.cfg.alpha_far * np.abs(log_far[u] - log_far[v])

            w = np.exp(np.clip(log_w, -20.0, 0.0))
            u_list.append(u)
            v_list.append(v)
            w_list.append(w)

        if not u_list:
            self.W_ = sparse.csr_matrix((n, n), dtype=np.float64)
            self.L_ = sparse.csr_matrix((n, n), dtype=np.float64)
            return self

        rows = np.concatenate(u_list)
        cols = np.concatenate(v_list)
        vals = np.concatenate(w_list)

        # Symmetrize: W_sym = 0.5 * (W + W^T) so Graph Laplacian is guaranteed symmetric positive semi-definite
        W_dir = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
        W_sym = 0.5 * (W_dir + W_dir.T)
        deg = np.asarray(W_sym.sum(axis=1)).ravel()
        L = sparse.diags(deg, format="csr") - W_sym

        self.W_ = W_sym
        self.L_ = L
        return self

    def solve_equilibrium(
        self,
        obs_node_idx: np.ndarray,
        obs_residuals: np.ndarray,
        obs_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve (D_obs + lam * L + gamma * I) f = b via Jacobi-preconditioned Conjugate Gradient.

        Returns:
            f: equilibrium residual adjustment for every node in V (length n_nodes)
            comp_strength: local neighbor observation conductance for each node (uncertainty proxy)
        """
        assert self.L_ is not None and self.W_ is not None
        n = self.n_nodes_
        w = np.ones(len(obs_node_idx), dtype=np.float64) if obs_weights is None else obs_weights.astype(np.float64)

        d_obs = np.bincount(obs_node_idx, weights=w, minlength=n)
        b = np.bincount(obs_node_idx, weights=w * obs_residuals, minlength=n)

        A = (
            sparse.diags(d_obs + self.cfg.gamma_prior, format="csr")
            + self.cfg.lam_smooth * self.L_
        )
        # Jacobi (diagonal) preconditioner makes CG converge in ~40-100 iterations even on 50k+ nodes!
        diag_A = A.diagonal()
        M_inv = sparse.diags(1.0 / np.maximum(diag_A, 1e-12), format="csr")

        f, info = cg(A, b, M=M_inv, rtol=1e-7, maxiter=1500)
        if info != 0:
            logger.warning("CG did not reach rtol=1e-7 (info=%d); residual norm check advised.", info)

        # Effective local comparable conductance from neighboring observed parcels
        comp_strength = np.asarray(self.W_ @ np.minimum(d_obs, 5.0)).ravel()
        return f, comp_strength


def estimate_repeat_sales_sigma_tx(
    df: pl.DataFrame,
    price_col: str = "prix_m2_bati",
    min_days: int = 180,
    max_days: int = 1095,
    surface_col: str | None = "surface_bati_appartement",
) -> dict[str, float]:
    """Estimate irreducible Dirac transaction noise sigma_tx from short-horizon same-parcel repeat sales.

    For two sales of the same asset separated by <= 3 years (after removing quarter market trend),
    Var(log P_2 - log P_1 - delta_market) = 2 * sigma_tx^2 -> sigma_tx = sd / sqrt(2).
    """
    cols = ["id_parcelle", "date_mutation", "annee", "trimestre", price_col]
    if surface_col and surface_col in df.columns:
        cols.append(surface_col)

    sub = (
        df.select(cols)
        .filter(pl.col(price_col).is_not_null() & (pl.col(price_col) > 0))
        .with_columns(
            (pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("_q"),
            pl.col(price_col).log().alias("_logp"),
        )
    )
    # Remove aggregate quarterly trend
    q_means = sub.group_by("_q").agg(pl.col("_logp").median().alias("_qmed"))
    sub = sub.join(q_means, on="_q", how="left").with_columns((pl.col("_logp") - pl.col("_qmed")).alias("_lp_detr"))

    # Pair consecutive sales on same parcel
    sub = sub.sort(["id_parcelle", "date_mutation"])
    if surface_col and surface_col in df.columns:
        # Require same surface (rounded to nearest 1 m² for appts/houses, or ±5% check below for TAB)
        sub = sub.with_columns(pl.col(surface_col).alias("_surf_val"))
        grp_keys = ["id_parcelle"]
    else:
        grp_keys = ["id_parcelle"]

    pairs = (
        sub.with_columns(
            pl.col("date_mutation").shift(1).over(grp_keys).alias("d_prev"),
            pl.col("_lp_detr").shift(1).over(grp_keys).alias("lp_prev"),
            *(
                [pl.col("_surf_val").shift(1).over(grp_keys).alias("surf_prev")]
                if (surface_col and surface_col in df.columns)
                else []
            ),
        )
        .filter(pl.col("d_prev").is_not_null())
        .with_columns(
            (pl.col("date_mutation") - pl.col("d_prev")).dt.total_days().alias("dt_days"),
            (pl.col("_lp_detr") - pl.col("lp_prev")).alias("dlogp"),
        )
        .filter((pl.col("dt_days") >= min_days) & (pl.col("dt_days") <= max_days))
    )
    if surface_col and surface_col in df.columns:
        pairs = pairs.filter(
            (pl.col("_surf_val") > 0)
            & (pl.col("surf_prev") > 0)
            & ((pl.col("_surf_val") / pl.col("surf_prev")).is_between(0.95, 1.05))
        )
    if pairs.height < 50:
        return {"n_pairs": float(pairs.height), "sigma_tx": float("nan")}

    dl = pairs["dlogp"].to_numpy()
    # Robust MAD estimator (immune to occasional major renovations or typing errors)
    mad = float(np.median(np.abs(dl - np.median(dl))))
    sigma_diff_mad = 1.4826 * mad
    sigma_tx_mad = sigma_diff_mad / np.sqrt(2.0)
    # Trimmed std [2%, 98%]
    q02, q98 = np.quantile(dl, [0.02, 0.98])
    sigma_tx_trim = float(np.std(dl[(dl >= q02) & (dl <= q98)]) / np.sqrt(2.0))

    return {
        "n_pairs": float(pairs.height),
        "sigma_tx": float(sigma_tx_mad),
        "sigma_tx_mad_pct": round(100.0 * sigma_tx_mad, 2),
        "sigma_tx_trim_pct": round(100.0 * sigma_tx_trim, 2),
    }
