"""Unit tests for Phase 5 exact Shapley-Owen decomposition, GTFS shortest paths, and Sit@del parcel IDs."""

from __future__ import annotations

import itertools

import numpy as np

from lvt_idf.analysis.phase5_land_rent_decomp import (
    _ols_r2,
    compute_exact_shapley_decomposition,
)
from lvt_idf.data.enrich_phase5 import (
    _canonical_id_parcelle,
    compute_shortest_paths_minutes,
)


def test_exact_shapley_owen_additivity_and_bounds() -> None:
    """Verify exact additivity sum(phi_k) == R²_full and unique <= phi <= solo on correlated blocks."""
    rng = np.random.default_rng(123)
    n = 1500
    z_shared = rng.normal(size=n)  # spatial sorting latent factor shared across blocks
    x1 = 0.7 * z_shared + rng.normal(scale=0.7, size=n)
    x2 = 0.5 * z_shared + rng.normal(scale=0.8, size=n)
    x3 = rng.normal(scale=1.0, size=n)  # orthogonal physical shock
    x4 = 0.8 * z_shared + rng.normal(scale=0.6, size=n)
    y = 1.2 * x1 + 0.6 * x2 - 0.5 * x3 + 1.5 * x4 + rng.normal(scale=0.5, size=n)

    mats = {
        "B1": x1[:, None],
        "B2": x2[:, None],
        "B3": x3[:, None],
        "B4": x4[:, None],
    }
    blocks = list(mats.keys())
    subset_r2 = {frozenset(): 0.0}
    for r in range(1, len(blocks) + 1):
        for comb in itertools.combinations(blocks, r):
            X = np.hstack([mats[b] for b in comb])
            subset_r2[frozenset(comb)] = _ols_r2(X, y)

    res = compute_exact_shapley_decomposition(subset_r2, blocks)
    # 1. Exact additivity of Shapley values
    assert np.isclose(sum(res["shapley"].values()), res["r2_full"], atol=1e-10)
    assert np.isclose(sum(res["shapley_share_pct"].values()), 100.0, atol=1e-6)
    # 2. Positive shared/sorting variance due to z_shared
    assert res["shared_sorting_variance"] > 0.15
    # 3. For positively correlated blocks (B1, B2, B4), unique <= shapley <= solo
    for b in ("B1", "B2", "B4"):
        assert res["unique_lower_bound"][b] <= res["shapley"][b] + 1e-6
        assert res["shapley"][b] <= res["solo_upper_bound"][b] + 1e-6
    # 4. Orthogonal block B3 has unique ~= shapley ~= solo (allowing tiny finite-sample suppressor)
    assert abs(res["unique_lower_bound"]["B3"] - res["solo_upper_bound"]["B3"]) < 0.02
    lo3 = min(res["unique_lower_bound"]["B3"], res["solo_upper_bound"]["B3"])
    hi3 = max(res["unique_lower_bound"]["B3"], res["solo_upper_bound"]["B3"])
    assert lo3 - 1e-6 <= res["shapley"]["B3"] <= hi3 + 1e-6


def test_gtfs_reverse_dijkstra() -> None:
    """Verify reverse shortest-path travel times to a transit hub."""
    nodes = ["A", "B", "C", "HUB"]
    edges = {
        "A": [("B", 4.0), ("C", 15.0)],
        "B": [("C", 3.0), ("HUB", 12.0)],
        "C": [("HUB", 5.0)],
    }
    d = compute_shortest_paths_minutes(nodes, edges, ["HUB"])
    assert d["HUB"] == 0.0
    assert d["C"] == 5.0
    assert d["B"] == 8.0  # B -> C -> HUB = 3 + 5 = 8 < 12
    assert d["A"] == 12.0  # A -> B -> C -> HUB = 4 + 3 + 5 = 12


def test_canonical_sitadel_parcel_id() -> None:
    """Verify Sit@del (COMM, SEC, NUM) -> 14-char Etalab id_parcelle normalization."""
    assert _canonical_id_parcelle("75108", "AN", "55") == "75108000AN0055"
    assert _canonical_id_parcelle("77440", "X", "216") == "774400000X0216"
    assert _canonical_id_parcelle("92009", "0L", "2") == "920090000L0002"
    assert _canonical_id_parcelle("91479", "123AB", "7") == "91479123AB0007"
    assert _canonical_id_parcelle("91479", "", "7") is None
