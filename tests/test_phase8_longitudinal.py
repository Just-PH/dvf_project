"""Unit tests for Phase 8A longitudinal borrowing-capacity index and BMN repeat-sales index."""

from __future__ import annotations

import numpy as np
import polars as pl

from lvt_idf.analysis.phase8_longitudinal_gpe_rents import (
    _build_bmn_repeat_sales_index,
    compute_borrowing_capacity_index,
)


def test_borrowing_capacity_index_rate_shock() -> None:
    """20-year annuity borrowing capacity drops ~18-20% when mortgage rate rises from 1.2% to 3.8%."""
    rates = np.array([1.2, 2.5, 3.8])
    cap = compute_borrowing_capacity_index(rates, term_years=20, base_idx=0)
    assert np.isclose(cap[0], 100.0)
    assert 78.0 <= cap[2] <= 84.0


def test_bmn_repeat_sales_exact_recovery() -> None:
    """BMN repeat-sales estimator recovers exact synthetic quarterly log-price path."""
    true_idx = {"2019Q1": 90.0, "2020Q1": 100.0, "2022Q1": 115.0, "2024Q1": 98.0}
    rows = []
    qs = list(true_idx.keys())
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            rows.append({"q1": qs[i], "q2": qs[j], "dlogp": float(np.log(true_idx[qs[j]] / true_idx[qs[i]]))})
    df = pl.DataFrame(rows)
    res = _build_bmn_repeat_sales_index(df, "q1", "q2", "dlogp", "idx")
    got = dict(zip(res["quarter"].to_list(), res["idx"].to_list(), strict=False))
    for q, tv in true_idx.items():
        assert np.isclose(got[q], tv, rtol=1e-3)
