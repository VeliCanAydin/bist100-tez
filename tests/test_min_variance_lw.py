"""Validation tests for MinVarianceLW portfolio model.

Tests on synthetic data: 252 days x 15 assets.
Verifies:
  1. Weights sum to 1.0
  2. All weights are non-negative
  3. MinVarianceLW has lower variance than equal-weighted (using LW covariance)
  4. Shrinkage intensity is stored and in valid range [0, 1]
  5. MinVarianceLW weights differ from MinVariance weights (different covariance)
  6. Both models produce valid portfolios on the same data
"""

import numpy as np
import pandas as pd

from src.covariance import ledoit_wolf_covariance, sample_covariance
from src.models.mpt_lw import MinVarianceLW
from src.models.min_variance import MinVariance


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


def test_min_variance_lw_basic():
    """Test MinVarianceLW model produces valid weights."""
    print("=" * 60)
    print("TEST: MinVarianceLW basic constraints")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVarianceLW()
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

    # 3. Lower variance than equal-weighted (using LW covariance)
    cov_lw, _ = ledoit_wolf_covariance(returns)
    w_lw = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    var_lw = float(w_lw @ cov_lw @ w_lw)
    var_ew = float(w_ew @ cov_lw @ w_ew)
    assert var_lw <= var_ew + 1e-10, (
        f"MinVarianceLW variance ({var_lw:.6f}) > EW variance ({var_ew:.6f})"
    )
    print(f"  [PASS] MinVarianceLW variance ({var_lw:.6f}) <= EW variance ({var_ew:.6f})")
    print(f"         Reduction: {(1 - var_lw / var_ew) * 100:.2f}%")

    # Print weight distribution
    print(f"  Non-zero weights: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Max weight: {weights.max():.4f}")
    print()


def test_shrinkage_intensity():
    """Test that shrinkage intensity is stored and valid."""
    print("=" * 60)
    print("TEST: Shrinkage intensity")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVarianceLW()

    # Before fitting, should be None
    assert model.last_shrinkage_intensity is None, (
        "Shrinkage intensity should be None before get_weights()"
    )
    print("  [PASS] Shrinkage intensity is None before fitting")

    weights = model.get_weights(returns)

    # After fitting, should be in [0, 1]
    alpha = model.last_shrinkage_intensity
    assert alpha is not None, "Shrinkage intensity is None after get_weights()"
    assert 0.0 <= alpha <= 1.0, (
        f"Shrinkage intensity {alpha} outside [0, 1]"
    )
    print(f"  [PASS] Shrinkage intensity: {alpha:.6f} (in [0, 1])")
    print()


def test_lw_vs_sample_covariance_weights():
    """Test that LW and sample covariance produce different weights."""
    print("=" * 60)
    print("TEST: MinVarianceLW vs MinVariance weight comparison")
    print("=" * 60)

    returns = _make_synthetic_returns()

    model_lw = MinVarianceLW()
    model_mv = MinVariance()

    weights_lw = model_lw.get_weights(returns)
    weights_mv = model_mv.get_weights(returns)

    # Both should be valid
    assert abs(weights_lw.sum() - 1.0) < 1e-8, "LW weights don't sum to 1"
    assert abs(weights_mv.sum() - 1.0) < 1e-8, "MV weights don't sum to 1"
    assert (weights_lw >= -1e-10).all(), "LW has negative weights"
    assert (weights_mv >= -1e-10).all(), "MV has negative weights"
    print("  [PASS] Both models produce valid weights")

    # Weights should be different (LW shrinkage changes the covariance)
    max_diff = (weights_lw - weights_mv).abs().max()
    mean_diff = (weights_lw - weights_mv).abs().mean()
    print(f"  Max weight difference:  {max_diff:.6f}")
    print(f"  Mean weight difference: {mean_diff:.6f}")

    # With 15 assets and 252 days, shrinkage should have a noticeable effect
    assert max_diff > 1e-6, (
        f"Weights are suspiciously identical (max diff={max_diff:.2e}). "
        "LW shrinkage should produce different weights from sample covariance."
    )
    print("  [PASS] Weights are different (shrinkage has an effect)")

    # Compare portfolio volatilities under each model's own covariance
    cov_sample = sample_covariance(returns)
    cov_lw, shrinkage = ledoit_wolf_covariance(returns)

    vol_mv_sample = np.sqrt(float(weights_mv.values @ cov_sample @ weights_mv.values))
    vol_lw_lw = np.sqrt(float(weights_lw.values @ cov_lw @ weights_lw.values))

    print(f"  MinVar annualised vol (sample cov): {vol_mv_sample:.4f}")
    print(f"  MinVarianceLW annualised vol (LW cov):    {vol_lw_lw:.4f}")
    print(f"  Shrinkage intensity: {shrinkage:.6f}")
    print()


def test_model_name():
    """Test that the model name is set correctly."""
    print("=" * 60)
    print("TEST: Model name")
    print("=" * 60)

    model = MinVarianceLW()
    assert model.name == "MPT_LW", f"Expected 'MPT_LW', got '{model.name}'"
    print(f"  [PASS] Model name is '{model.name}'")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")

    test_min_variance_lw_basic()
    test_shrinkage_intensity()
    test_lw_vs_sample_covariance_weights()
    test_model_name()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
