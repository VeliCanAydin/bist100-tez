"""HRP with RMT-filtered (denoised) covariance.

Uses the standard correlation distance for clustering but replaces the
sample covariance matrix with a Random Matrix Theory filtered estimator
for the recursive bisection step.  Noise eigenvalues consistent with
the Marchenko-Pastur distribution are shrunk, keeping only statistically
significant signal eigenvalues.
"""

import logging

import pandas as pd

from src.covariance import rmt_filtered_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)


class HRPRMT(BaseModel, HRPBase):
    """HRP using RMT-filtered covariance for bisection.

    The clustering hierarchy is identical to base HRP (correlation distance),
    but the covariance matrix fed into recursive bisection has been denoised
    using the Marchenko-Pastur law.  This filters out eigenvalues attributable
    to estimation noise, producing cleaner risk estimates.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Initialize the HRP-RMT model.

        Parameters
        ----------
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_RMT")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=rmt_filtered_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute HRP-RMT portfolio weights.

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
            "HRP_RMT portfolio -- non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )
        return weights
