"""HRP with Mutual Information distance.

Replaces the standard Pearson correlation distance with a normalised
mutual-information-based metric that captures nonlinear dependencies
between asset return series.  The covariance estimator and allocation
logic remain identical to the base HRP.
"""

import logging

import pandas as pd

from src.covariance import sample_covariance
from src.distance import mutual_information_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)


class HRPMI(BaseModel, HRPBase):
    """HRP using mutual-information distance for clustering.

    Mutual information captures nonlinear dependence structures that
    Pearson correlation misses, potentially producing a more informative
    hierarchical tree.  The covariance matrix used for recursive bisection
    is still the standard sample covariance.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Initialize the HRP-MI model.

        Parameters
        ----------
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_MI")
        HRPBase.__init__(
            self,
            distance_func=mutual_information_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute HRP-MI portfolio weights.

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
            "HRP_MI portfolio -- non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )
        return weights
