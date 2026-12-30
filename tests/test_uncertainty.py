"""Tests for uncertainty metrics, conformal quantiles, CRPS, and Moran's I."""

import numpy as np

from digisylva_uq.uncertainty import (
    _conformal_quantile,
    empirical_crps,
    global_morans_i_knn,
    interval_metrics,
)


def test_conformal_quantile_finite_sample_guarantee() -> None:
    rng = np.random.default_rng(0)
    scores = rng.exponential(scale=2.0, size=200)
    q90 = _conformal_quantile(scores, alpha=0.10)
    assert np.mean(scores <= q90) >= 0.90


def test_interval_metrics_perfect_vs_miss() -> None:
    y = np.array([10.0, 20.0, 30.0])
    m_hit = interval_metrics(y, y - 2.0, y + 2.0, alpha=0.10)
    m_tight_hit = interval_metrics(y, y - 0.2, y + 0.2, alpha=0.10)
    m_miss = interval_metrics(y, y - 0.5, y - 0.1, alpha=0.10)
    assert m_hit["empirical_coverage"] == 1.0
    assert m_hit["mpiw"] == 4.0
    assert m_hit["winkler_score"] == 4.0
    assert m_miss["empirical_coverage"] == 0.0
    assert m_miss["winkler_score"] > m_tight_hit["winkler_score"]


def test_empirical_crps_nonnegative_and_exact_zero() -> None:
    y = np.array([5.0, 10.0])
    perfect = np.tile(y[:, None], (1, 20))
    assert np.allclose(empirical_crps(perfect, y), 0.0)
    noisy = perfect + np.linspace(-2.0, 2.0, 20)[None, :]
    crps = empirical_crps(noisy, y)
    assert np.all(crps > 0.0)


def test_morans_i_detects_positive_spatial_autocorrelation() -> None:
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    coords = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    smooth = xs.ravel().astype(float)
    res = global_morans_i_knn(coords, smooth, k=4, n_perm=199, seed=42)
    assert res["morans_i"] > 0.7
    assert res["p_value"] < 0.05
