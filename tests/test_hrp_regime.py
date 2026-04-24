"""Validation tests for the HRP_REGIME model (HMM regime detection + HRP).

Tests
-----
1. Basic weight constraints (sum to 1, non-negative) on random data.
2. Regime detection on synthetic data with two distinct volatility periods:
   first 126 days low-vol, next 126 days high-vol.  The HMM should detect
   2 regimes and label them differently.
3. Crisis adjustment produces different weights from base HRP.
4. Graceful fallback when returns are too short for HMM fitting.
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.hrp_regime import HRPRegime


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

    mu_daily = rng.uniform(0.05, 0.20, n_assets) / 252

    returns = rng.multivariate_normal(mu_daily, cov_daily, size=n_days)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=tickers)


def _make_regime_switching_returns(
    n_days_per_regime: int = 126,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate returns with two distinct volatility regimes.

    First half: low-vol (daily std ~ 0.5%).
    Second half: high-vol (daily std ~ 3%).
    """
    rng = np.random.default_rng(seed)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]

    # Regime 1: calm (low volatility)
    low_vol = 0.005
    returns_calm = rng.normal(
        loc=0.0003,
        scale=low_vol,
        size=(n_days_per_regime, n_assets),
    )

    # Regime 2: crisis (high volatility)
    high_vol = 0.03
    returns_crisis = rng.normal(
        loc=-0.001,
        scale=high_vol,
        size=(n_days_per_regime, n_assets),
    )

    returns = np.vstack([returns_calm, returns_crisis])
    return pd.DataFrame(returns, columns=tickers)


def _validate_weights(weights: pd.Series, model_name: str) -> None:
    """Assert that weights satisfy long-only constraints."""
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: weights sum to {weights.sum()}, expected 1.0"
    )
    print(f"  [PASS] {model_name} weights sum to {weights.sum():.10f}")

    assert (weights >= -1e-10).all(), (
        f"{model_name}: negative weights found: {weights[weights < 0]}"
    )
    print(
        f"  [PASS] {model_name} all weights non-negative "
        f"(min={weights.min():.2e})"
    )

    print(
        f"         Non-zero: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"max={weights.max():.4f}"
    )


def test_basic_weight_constraints():
    """HRP_REGIME produces valid portfolio weights on random data."""
    print("=" * 60)
    print("TEST: HRP_REGIME basic weight constraints")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPRegime(n_regimes=2)
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_REGIME")

    # Verify regime labels were stored
    assert model.regime_labels_ is not None, (
        "HRP_REGIME: regime_labels_ should be populated after get_weights"
    )
    print(
        f"  [PASS] regime_labels_ stored "
        f"({len(model.regime_labels_)} observations)"
    )
    print()


def test_hmm_detects_two_regimes():
    """HMM correctly detects two distinct volatility regimes.

    Uses synthetic data with a clear structural break at the midpoint:
    low-vol for 126 days, then high-vol for 126 days.
    """
    print("=" * 60)
    print("TEST: HMM detects two distinct volatility regimes")
    print("=" * 60)

    returns = _make_regime_switching_returns(n_days_per_regime=126)
    model = HRPRegime(n_regimes=2)

    # Compute market return proxy
    market_returns = returns.mean(axis=1)

    # Fit HMM
    current_regime, regime_params, hmm_model = model._fit_hmm(market_returns)

    # The HMM should produce exactly 2 regime labels
    unique_regimes = np.unique(model.regime_labels_)
    assert len(unique_regimes) == 2, (
        f"Expected 2 unique regimes, got {len(unique_regimes)}: "
        f"{unique_regimes}"
    )
    print(f"  [PASS] HMM detected {len(unique_regimes)} regimes")

    # The crisis regime should have higher mean rolling vol
    crisis_regime = regime_params["crisis_regime"]
    calm_regime = 1 - crisis_regime
    assert regime_params["vols"][crisis_regime] > regime_params["vols"][calm_regime], (
        "Crisis regime should have higher mean volatility than calm regime"
    )
    print(
        f"  [PASS] Crisis regime (state={crisis_regime}) has higher "
        f"mean vol ({regime_params['vols'][crisis_regime]:.6f}) than "
        f"calm regime ({regime_params['vols'][calm_regime]:.6f})"
    )

    # Check that the last observation (high-vol period) is classified
    # as crisis.  With a very clear vol break, this should hold.
    assert current_regime == crisis_regime, (
        f"Expected last observation to be crisis regime "
        f"(state={crisis_regime}), got state={current_regime}"
    )
    print(
        f"  [PASS] Last observation classified as CRISIS "
        f"(state={current_regime})"
    )

    # Verify regime labels show a transition roughly at the midpoint
    n_total = len(model.regime_labels_)
    midpoint = n_total // 2
    # The majority of the first half should be one regime, second half another
    first_half_dominant = np.bincount(
        model.regime_labels_[:midpoint]
    ).argmax()
    second_half_dominant = np.bincount(
        model.regime_labels_[midpoint:]
    ).argmax()
    assert first_half_dominant != second_half_dominant, (
        "First half and second half should be dominated by different regimes"
    )
    print(
        f"  [PASS] Regime transition detected around midpoint "
        f"(first_half={first_half_dominant}, second_half={second_half_dominant})"
    )
    print()


def test_crisis_adjustment_differs_from_base():
    """In crisis regime, adjusted weights should differ from base HRP."""
    print("=" * 60)
    print("TEST: Crisis regime produces different weights from base HRP")
    print("=" * 60)

    # Use regime-switching data so the last observation is in crisis
    returns = _make_regime_switching_returns(n_days_per_regime=126)
    model = HRPRegime(n_regimes=2)
    w_regime = model.get_weights(returns)

    base_model = HRP()
    w_base = base_model.get_weights(returns)

    _validate_weights(w_regime, "HRP_REGIME")

    max_diff = (w_regime - w_base).abs().max()
    assert max_diff > 1e-6, (
        f"Regime weights should differ from base HRP "
        f"(max diff={max_diff:.2e})"
    )
    print(f"  [PASS] Regime vs base HRP: max weight diff = {max_diff:.6f}")

    # Print comparison
    print()
    print("  Weight comparison (top 5 by HRP weight):")
    df = pd.DataFrame({"HRP_BASE": w_base, "HRP_REGIME": w_regime})
    df["diff"] = (df["HRP_REGIME"] - df["HRP_BASE"]).abs()
    top5 = df["HRP_BASE"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


def test_calm_regime_matches_base():
    """In calm regime, weights should match base HRP (no adjustment)."""
    print("=" * 60)
    print("TEST: Calm regime uses base HRP weights unchanged")
    print("=" * 60)

    # Construct data where the last observation is calm:
    # reverse the regime order -- crisis first, calm last
    returns_crisis = _make_regime_switching_returns(
        n_days_per_regime=126
    )
    # Flip so calm period is last
    returns_flipped = returns_crisis.iloc[::-1].reset_index(drop=True)

    model = HRPRegime(n_regimes=2)
    w_regime = model.get_weights(returns_flipped)

    base_model = HRP()
    w_base = base_model.get_weights(returns_flipped)

    _validate_weights(w_regime, "HRP_REGIME_CALM")

    # In calm regime the model should return base weights (no adjustment)
    max_diff = (w_regime - w_base).abs().max()
    assert max_diff < 1e-10, (
        f"In calm regime, weights should match base HRP exactly "
        f"(max diff={max_diff:.2e})"
    )
    print(
        f"  [PASS] Calm regime weights match base HRP "
        f"(max diff={max_diff:.2e})"
    )
    print()


def test_fallback_on_short_data():
    """Model gracefully falls back to base HRP on very short data."""
    print("=" * 60)
    print("TEST: Graceful fallback on insufficient data for HMM")
    print("=" * 60)

    # 30 observations -- enough for HRP but too few for HMM
    # (need 21 for rolling vol + 42 minimum)
    returns = _make_synthetic_returns(n_days=30)
    model = HRPRegime(n_regimes=2)
    weights = model.get_weights(returns)

    _validate_weights(weights, "HRP_REGIME_FALLBACK")

    # Should have fallen back, so regime_labels_ is None
    assert model.regime_labels_ is None, (
        "With insufficient data, regime_labels_ should remain None "
        "(HMM should not have been fitted)"
    )
    print(
        f"  [PASS] Fell back to base HRP "
        f"(regime_labels_ is None as expected)"
    )
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_basic_weight_constraints()
    test_hmm_detects_two_regimes()
    test_crisis_adjustment_differs_from_base()
    test_calm_regime_matches_base()
    test_fallback_on_short_data()

    print("=" * 60)
    print("ALL HRP_REGIME TESTS PASSED")
    print("=" * 60)
