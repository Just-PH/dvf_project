"""Unit tests for Phase 8B SHA-256 deterministic folds and strict IAAO + VEI + Denmark metrics."""

from __future__ import annotations

import numpy as np

from lvt_idf.models.phase8_clean_cama import (
    compute_iaao_strict_metrics,
    deterministic_sha256_folds,
)


def test_sha256_folds_are_deterministic_and_balanced() -> None:
    keys = np.array([f"75105000AB{i:04d}" for i in range(1000)])
    f1 = deterministic_sha256_folds(keys, n_folds=5)
    f2 = deterministic_sha256_folds(keys, n_folds=5)
    assert np.array_equal(f1, f2)
    counts = np.bincount(f1, minlength=5)
    assert np.all((counts >= 160) & (counts <= 240))


def test_iaao_strict_vei_and_denmark_20pct_rule() -> None:
    rng = np.random.default_rng(42)
    y_true = np.exp(rng.normal(12.5, 0.6, size=2000))
    # Unbiased 10% log-normal error -> VEI near 0%, ~95% within ±20%
    y_pred = y_true * np.exp(rng.normal(0.0, 0.10, size=2000))
    m = compute_iaao_strict_metrics(y_true, y_pred)
    assert abs(m["vei_q75_q25_pct"]) < 3.0
    assert m["pct_within_20pct"] > 90.0
    assert m["pct_exceed_20pct_dk"] < 10.0
