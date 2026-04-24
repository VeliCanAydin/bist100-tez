"""HRP with Ledoit-Wolf shrinkage covariance.

Uses the standard correlation distance for clustering but replaces the
sample covariance matrix with the Ledoit-Wolf shrinkage estimator for
the recursive bisection step.  This reduces estimation error in the
risk allocation when the number of assets is large relative to the
lookback window.
"""

import logging

import pandas as pd

from src.covariance import ledoit_wolf_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)


class HRPLW(BaseModel, HRPBase):
    """HRP using Ledoit-Wolf shrinkage covariance for bisection.

    The clustering hierarchy is identical to base HRP (correlation distance),
    but the covariance matrix fed into recursive bisection uses optimal
    linear shrinkage, producing more stable weight allocations.

    Note: ``ledoit_wolf_covariance`` returns ``(cov, shrinkage_intensity)``.
    ``HRPBase._compute_hrp_weights`` already unpacks the tuple automatically.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Initialize the HRP-LW model.

        Parameters
        ----------
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_LW")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=ledoit_wolf_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute HRP-LW portfolio weights.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns, shape ``(T, N)``.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")
        if len(returns) < 2:
            raise ValueError(
                f"Need at least 2 return observations, got {len(returns)}."
            )
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        weights = self._compute_hrp_weights(returns)
        logger.info(
            "HRP_LW portfolio -- non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )
        return weights
