"""Equal-Weighted (1/N) portfolio model.

The equal-weight strategy allocates identical fractions to every asset in the
universe, completely ignoring return and risk estimates.  Despite its
simplicity, DeMiguel, Garlappi & Uppal (2009) showed that 1/N is surprisingly
hard to beat out-of-sample because estimation error in mean-variance inputs
often outweighs the theoretical diversification gains.

Reference
---------
DeMiguel, V., Garlappi, L., & Uppal, R. (2009).
    Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio
    Strategy?  *The Review of Financial Studies*, 22(5), 1915-1953.
"""

import logging

import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class EqualWeight(BaseModel):
    """Equal-Weighted (1/N) Portfolio. Primary benchmark.

    Assigns weight 1/N to each of the N assets in the universe, regardless of
    any statistical properties of the return series.
    """

    def __init__(self) -> None:
        """Initialize the EqualWeight model."""
        super().__init__(name="EW")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute equal portfolio weights for all assets.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns covering the lookback window.
            Shape: (lookback_days, n_stocks). Columns are ticker symbols.
            The return values themselves are not used; only the column index
            matters.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol, each equal to 1/N
            where N is the number of assets.

        Raises
        ------
        ValueError
            If the returns DataFrame has no columns.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")

        weight = 1.0 / n_assets
        weights = pd.Series(weight, index=returns.columns)

        logger.debug("EW weights: 1/%d = %.6f for each asset", n_assets, weight)
        return weights
