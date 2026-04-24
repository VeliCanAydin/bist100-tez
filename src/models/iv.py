"""Inverse-Volatility weighted portfolio model.

Each asset receives a weight inversely proportional to its realized volatility,
so that lower-volatility assets get larger allocations.  This is a simple
risk-based approach that requires no covariance or return estimates beyond
individual asset standard deviations.

The strategy can be seen as a diagonal approximation to the minimum-variance
portfolio: it ignores correlations but still tilts toward lower-risk assets,
which historically improves risk-adjusted returns relative to equal weighting.

Reference
---------
Kirby, C., & Ostdiek, B. (2012).
    It's All in the Timing: Simple Active Portfolio Strategies that
    Outperform Naive Diversification.  *Journal of Financial and Quantitative
    Analysis*, 47(2), 437-467.
"""

import logging

import numpy as np
import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)

_EPSILON = 1e-10


class InverseVolatility(BaseModel):
    """Inverse-Volatility Weighted. w_i = (1/sigma_i) / sum(1/sigma_j).

    Weights are proportional to the reciprocal of each asset's realized
    (sample) standard deviation over the lookback window.  Assets with lower
    volatility receive larger allocations.
    """

    def __init__(self) -> None:
        """Initialize the InverseVolatility model."""
        super().__init__(name="IV")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute inverse-volatility portfolio weights.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns covering the lookback window.
            Shape: (lookback_days, n_stocks). Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  All non-negative and
            summing to 1.0.

        Raises
        ------
        ValueError
            If the returns DataFrame has no columns or fewer than 2 rows
            (cannot compute standard deviation with fewer than 2 observations).
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")
        if len(returns) < 2:
            raise ValueError(
                "Need at least 2 return observations to compute volatility, "
                f"got {len(returns)}."
            )

        # Realized volatility: sample std of daily returns per asset.
        vol = returns.std(ddof=1)

        # Replace zero (or near-zero) volatilities with epsilon to avoid
        # division by zero.  This can happen if an asset has constant price
        # over the lookback window (e.g., trading halt).
        vol = vol.clip(lower=_EPSILON)

        inv_vol = 1.0 / vol
        weights = inv_vol / inv_vol.sum()

        # Ensure exact summation to 1.0 after floating-point arithmetic.
        weights = weights / weights.sum()

        logger.debug(
            "IV weights — vol range: [%.6f, %.6f], weight range: [%.6f, %.6f]",
            vol.min(),
            vol.max(),
            weights.min(),
            weights.max(),
        )
        return weights
