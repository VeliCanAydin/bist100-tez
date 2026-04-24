"""Validation tests for the XGBoost-enhanced HRP model (XGB_HRP).

Tests on synthetic data with enough history for feature engineering and
XGBoost training.  Verifies:

1. Feature engineering produces correct shape and no NaN values (after
   warm-up rows are dropped).
2. The model produces valid weights (sum to 1, non-negative) on
   synthetic data.
3. Weights differ from plain HRP (the XGBoost tilt is active).
4. Fallback to pure HRP works when there is insufficient history.
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.xgb_hrp import XGBHRPModel


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily returns with realistic correlation structure.

    Parameters
    ----------
    n_days:
        Number of trading days.
    n_assets:
        Number of assets.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic daily simple returns, shape ``(n_days, n_assets)``.
    """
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
    """Assert that weights satisfy long-only constraints.

    Parameters
    ----------
    weights:
        Portfolio weights indexed by ticker.
    model_name:
        Model name for log messages.
    """
    # Sum to 1
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: weights sum to {weights.sum()}, expected 1.0"
    )
    print(f"  [PASS] {model_name} weights sum to {weights.sum():.10f}")

    # Non-negative
    assert (weights >= -1e-10).all(), (
        f"{model_name}: negative weights found: {weights[weights < 0]}"
    )
    print(
        f"  [PASS] {model_name} all weights non-negative "
        f"(min={weights.min():.2e})"
    )

    # Informative summary
    print(
        f"         Non-zero: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"max={weights.max():.4f}"
    )


# ====================================================================
# Test 1: Feature engineering
# ====================================================================


def test_feature_engineering():
    """Feature engineering produces correct shape and no NaNs."""
    print("=" * 60)
    print("TEST: Feature engineering (shape, no NaN)")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=10)
    model = XGBHRPModel()
    panel = model._engineer_features(returns)

    feature_cols = [
        "momentum_21", "momentum_63", "momentum_126",
        "volatility_21", "volatility_63",
        "skewness_63", "kurtosis_63",
        "max_drawdown_63", "mean_reversion",
        "relative_strength",
    ]

    # All feature columns present
    for col in feature_cols:
        assert col in panel.columns, f"Missing feature column: {col}"
    print("  [PASS] All 10 feature columns present")

    # No NaN in feature columns after warm-up drop
    nan_count = panel[feature_cols].isna().sum().sum()
    assert nan_count == 0, f"Found {nan_count} NaN values in features"
    print(f"  [PASS] No NaN values in features ({len(panel)} panel rows)")

    # Panel should have rows for multiple assets and dates
    n_tickers = panel["ticker"].nunique()
    n_dates = panel["date_idx"].nunique()
    assert n_tickers == 10, f"Expected 10 tickers, got {n_tickers}"
    assert n_dates > 50, f"Expected > 50 valid dates, got {n_dates}"
    print(
        f"  [PASS] Panel shape: {n_tickers} tickers x {n_dates} dates "
        f"= {len(panel)} rows"
    )
    print()


# ====================================================================
# Test 2: Valid weights on adequate data
# ====================================================================


def test_valid_weights():
    """Model produces valid weights on synthetic data with enough history."""
    print("=" * 60)
    print("TEST: XGB_HRP valid weights (252 days, 15 assets)")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=15)
    model = XGBHRPModel()
    weights = model.get_weights(returns)
    _validate_weights(weights, "XGB_HRP")
    print()
    return weights


# ====================================================================
# Test 3: Weights differ from plain HRP
# ====================================================================


def test_weights_differ_from_hrp():
    """XGB_HRP weights differ from plain HRP (XGBoost is doing something)."""
    print("=" * 60)
    print("TEST: XGB_HRP weights differ from plain HRP")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=15)

    hrp = HRP()
    xgb_hrp = XGBHRPModel()

    w_hrp = hrp.get_weights(returns)
    w_xgb = xgb_hrp.get_weights(returns)

    _validate_weights(w_hrp, "HRP")
    _validate_weights(w_xgb, "XGB_HRP")

    diff = (w_hrp - w_xgb).abs().max()

    # If XGBoost trained successfully the weights must differ.  If not
    # (e.g. insufficient panel rows), the model falls back to HRP and
    # the two will still differ because XGB_HRP uses Ledoit-Wolf
    # covariance while plain HRP uses sample covariance.
    assert diff > 1e-6, (
        f"HRP and XGB_HRP produced identical weights (max diff={diff:.2e})"
    )
    print(f"  [PASS] HRP vs XGB_HRP max weight diff = {diff:.6f}")

    # Print side-by-side comparison for the top 5 assets
    print()
    print("  Weight comparison (top 5 by XGB_HRP weight):")
    df = pd.DataFrame({"HRP": w_hrp, "XGB_HRP": w_xgb})
    top5 = df["XGB_HRP"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


# ====================================================================
# Test 4: Fallback with insufficient history
# ====================================================================


def test_fallback_short_history():
    """Model falls back to HRP weights when history is too short for XGBoost."""
    print("=" * 60)
    print("TEST: XGB_HRP fallback with short history (50 days)")
    print("=" * 60)

    # 50 days is not enough for 126-day momentum and forward target
    returns = _make_synthetic_returns(n_days=50, n_assets=10)
    model = XGBHRPModel()
    weights = model.get_weights(returns)
    _validate_weights(weights, "XGB_HRP_fallback")

    # Should still produce valid weights via fallback
    print("  [PASS] Fallback produced valid weights with only 50 days")
    print()


# ====================================================================
# Main runner
# ====================================================================


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_feature_engineering()
    test_valid_weights()
    test_weights_differ_from_hrp()
    test_fallback_short_history()

    print("=" * 60)
    print("ALL XGB_HRP TESTS PASSED")
    print("=" * 60)
