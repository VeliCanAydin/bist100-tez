"""Validation tests for MinVariance and MaxSharpe portfolio models.

Tests on synthetic data: 252 days x 15 assets.
Verifies:
  1. Weights sum to 1.0
  2. All weights are non-negative
  3. MinVariance portfolio has lower variance than equal-weighted
  4. MaxSharpe portfolio has higher Sharpe ratio than equal-weighted
  5. Edge case: all negative expected returns triggers MinVariance fallback
"""

import numpy as np
import pandas as pd

from src.covariance import sample_covariance
from src.models.min_variance import MinVariance
from src.models.max_sharpe import MaxSharpe
from src.models.ew import EqualWeight


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily returns with realistic correlation structure."""
    rng = np.random.default_rng(seed)

    # Random positive-definite correlation via Wishart-like construction
    A = rng.standard_normal((n_assets, n_assets))
    cov_daily = (A @ A.T) / n_days
    # Scale to realistic daily vol range (1-3% daily)
    vols = rng.uniform(0.01, 0.03, n_assets)
    D = np.diag(vols / np.sqrt(np.diag(cov_daily)))
    cov_daily = D @ cov_daily @ D

    # Positive mean returns (annualised 5-20%)
    mu_daily = rng.uniform(0.05, 0.20, n_assets) / 252

    returns = rng.multivariate_normal(mu_daily, cov_daily, size=n_days)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=tickers)


def test_min_variance():
    """Test MinVariance model on synthetic data."""
    print("=" * 60)
    print("TEST: MinVariance")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVariance()
    weights = model.get_weights(returns)

    # 1. Weights sum to 1
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"Weights do not sum to 1: {weights.sum()}"
    )
    print(f"  [PASS] Weights sum to {weights.sum():.10f}")

    # 2. All non-negative
    assert (weights >= -1e-10).all(), (
        f"Negative weights found: {weights[weights < 0]}"
    )
    print(f"  [PASS] All weights non-negative (min={weights.min():.2e})")

    # 3. Lower variance than equal-weighted
    cov = sample_covariance(returns)
    w_mv = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    var_mv = float(w_mv @ cov @ w_mv)
    var_ew = float(w_ew @ cov @ w_ew)
    assert var_mv <= var_ew + 1e-10, (
        f"MinVar variance ({var_mv:.6f}) > EW variance ({var_ew:.6f})"
    )
    print(f"  [PASS] MinVar variance ({var_mv:.6f}) <= EW variance ({var_ew:.6f})")
    print(f"         Reduction: {(1 - var_mv / var_ew) * 100:.2f}%")

    # Print weight distribution
    print(f"  Non-zero weights: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Max weight: {weights.max():.4f}")
    print()


def test_max_sharpe():
    """Test MaxSharpe model on synthetic data."""
    print("=" * 60)
    print("TEST: MaxSharpe")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MaxSharpe()
    weights = model.get_weights(returns)

    # 1. Weights sum to 1
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"Weights do not sum to 1: {weights.sum()}"
    )
    print(f"  [PASS] Weights sum to {weights.sum():.10f}")

    # 2. All non-negative
    assert (weights >= -1e-10).all(), (
        f"Negative weights found: {weights[weights < 0]}"
    )
    print(f"  [PASS] All weights non-negative (min={weights.min():.2e})")

    # 3. Higher Sharpe than equal-weighted
    cov = sample_covariance(returns)
    mu = returns.mean().values * 252

    w_sr = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    ret_sr = float(w_sr @ mu)
    vol_sr = np.sqrt(float(w_sr @ cov @ w_sr))
    sharpe_sr = ret_sr / vol_sr if vol_sr > 0 else 0.0

    ret_ew = float(w_ew @ mu)
    vol_ew = np.sqrt(float(w_ew @ cov @ w_ew))
    sharpe_ew = ret_ew / vol_ew if vol_ew > 0 else 0.0

    assert sharpe_sr >= sharpe_ew - 1e-6, (
        f"MaxSharpe Sharpe ({sharpe_sr:.4f}) < EW Sharpe ({sharpe_ew:.4f})"
    )
    print(f"  [PASS] MaxSharpe SR ({sharpe_sr:.4f}) >= EW SR ({sharpe_ew:.4f})")
    print(f"         Improvement: {(sharpe_sr / sharpe_ew - 1) * 100:.2f}%")

    # Print weight distribution
    print(f"  Non-zero weights: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Max weight: {weights.max():.4f}")
    print()


def test_max_sharpe_negative_returns_fallback():
    """Test that MaxSharpe falls back to MinVariance when all returns are negative."""
    print("=" * 60)
    print("TEST: MaxSharpe negative-returns fallback")
    print("=" * 60)

    returns = _make_synthetic_returns()
    # Shift all returns to be negative
    returns = returns - returns.mean() - 0.01

    model = MaxSharpe()
    weights = model.get_weights(returns)

    # Should still produce valid weights
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"Weights do not sum to 1: {weights.sum()}"
    )
    assert (weights >= -1e-10).all(), (
        f"Negative weights found: {weights[weights < 0]}"
    )

    # Verify it matches MinVariance output
    mv_weights = MinVariance().get_weights(returns)
    diff = (weights - mv_weights).abs().max()
    assert diff < 1e-8, (
        f"Fallback weights differ from MinVariance by {diff:.2e}"
    )
    print(f"  [PASS] Fallback matches MinVariance (max diff={diff:.2e})")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")

    test_min_variance()
    test_max_sharpe()
    test_max_sharpe_negative_returns_fallback()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
