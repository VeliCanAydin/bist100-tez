"""Validation tests for HRP variant models: HRP_MI, HRP_LW, HRP_RMT.

Tests on synthetic data: 252 days x 15 assets.
Verifies for each variant:
  1. Weights sum to 1.0
  2. All weights are non-negative (long-only)
  3. Weights differ from base HRP (the variant is actually doing something)
  4. All four models produce mutually distinct weight vectors
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.hrp_mi import HRPMI
from src.models.hrp_lw import HRPLW
from src.models.hrp_rmt import HRPRMT


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily returns with realistic correlation structure."""
    rng = np.random.default_rng(seed)

    # Random positive-definite covariance via Wishart-like construction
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


def _validate_weights(weights: pd.Series, model_name: str) -> None:
    """Assert that weights satisfy long-only constraints."""
    # Sum to 1
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: weights sum to {weights.sum()}, expected 1.0"
    )
    print(f"  [PASS] {model_name} weights sum to {weights.sum():.10f}")

    # Non-negative
    assert (weights >= -1e-10).all(), (
        f"{model_name}: negative weights found: {weights[weights < 0]}"
    )
    print(f"  [PASS] {model_name} all weights non-negative (min={weights.min():.2e})")

    # Informative summary
    print(
        f"         Non-zero: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"max={weights.max():.4f}"
    )


def test_hrp_mi():
    """Test HRP-MI model produces valid, distinct weights."""
    print("=" * 60)
    print("TEST: HRP_MI (Mutual Information distance)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPMI()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_MI")
    print()
    return weights


def test_hrp_lw():
    """Test HRP-LW model produces valid, distinct weights."""
    print("=" * 60)
    print("TEST: HRP_LW (Ledoit-Wolf covariance)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPLW()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_LW")
    print()
    return weights


def test_hrp_rmt():
    """Test HRP-RMT model produces valid, distinct weights."""
    print("=" * 60)
    print("TEST: HRP_RMT (RMT-filtered covariance)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPRMT()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_RMT")
    print()
    return weights


def test_all_variants_differ():
    """Test that all four HRP variants produce mutually distinct weights."""
    print("=" * 60)
    print("TEST: All HRP variants produce different weights")
    print("=" * 60)

    returns = _make_synthetic_returns()

    models = {
        "HRP": HRP(),
        "HRP_MI": HRPMI(),
        "HRP_LW": HRPLW(),
        "HRP_RMT": HRPRMT(),
    }

    all_weights = {}
    for name, model in models.items():
        all_weights[name] = model.get_weights(returns)

    # Pairwise comparison: all should differ
    names = list(all_weights.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = (all_weights[names[i]] - all_weights[names[j]]).abs().max()
            assert diff > 1e-6, (
                f"{names[i]} and {names[j]} produced identical weights "
                f"(max diff={diff:.2e})"
            )
            print(f"  [PASS] {names[i]} vs {names[j]}: max diff = {diff:.6f}")

    # Print weight comparison table
    print()
    print("  Weight comparison (top 5 assets by HRP weight):")
    df = pd.DataFrame(all_weights)
    top5 = df["HRP"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_hrp_mi()
    test_hrp_lw()
    test_hrp_rmt()
    test_all_variants_differ()

    print("=" * 60)
    print("ALL HRP VARIANT TESTS PASSED")
    print("=" * 60)
