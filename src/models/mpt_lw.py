"""Minimum Variance Portfolio with Ledoit-Wolf Shrinkage Covariance.

Identical objective to the standard MinVariance model (leftmost point on the
efficient frontier), but replaces the sample covariance matrix with the
Ledoit-Wolf shrinkage estimator.  This reduces estimation error when the number
of assets is large relative to the number of observations, yielding more stable
out-of-sample portfolio weights.

Mathematical Formulation
------------------------
The covariance matrix used in the optimisation is:

.. math::

    \\Sigma_{\\text{LW}} = \\alpha \\, F + (1 - \\alpha) \\, S

where *S* is the sample covariance, *F* is a structured target (scaled
identity), and :math:`\\alpha` is the shrinkage intensity chosen to minimise
expected squared Frobenius loss.

The portfolio problem is then:

.. math::

    \\min_{\\mathbf{w}} \\quad \\mathbf{w}^\\top \\Sigma_{\\text{LW}} \\, \\mathbf{w}

subject to:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

Implementation Notes
--------------------
- Covariance is estimated via :func:`src.covariance.ledoit_wolf_covariance`.
- Optimisation uses scipy SLSQP with long-only and fully-invested constraints.
- If the solver fails to converge, a small ridge term is added and the
  optimisation is retried (identical fallback logic to MinVariance).
- The shrinkage intensity is stored for later analysis/reporting.

References
----------
Ledoit, O. & Wolf, M. (2004).
    A well-conditioned estimator for large-dimensional covariance matrices.
    *Journal of Multivariate Analysis*, 88(2), 365-411.

Markowitz, H. (1952).
    Portfolio Selection.  *The Journal of Finance*, 7(1), 77-91.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.covariance import ledoit_wolf_covariance
from src.models.base import BaseModel

logger = logging.getLogger(__name__)


def _portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Compute annualised portfolio variance.

    .. math::

        \\sigma_p^2 = \\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}

    Parameters
    ----------
    weights:
        Weight vector, shape ``(N,)``.
    cov_matrix:
        Annualised covariance matrix, shape ``(N, N)``.

    Returns
    -------
    float
        Portfolio variance (annualised).
    """
    return float(weights @ cov_matrix @ weights)


class MinVarianceLW(BaseModel):
    """MPT Minimum Variance + Ledoit-Wolf Shrinkage Covariance.

    Replaces sample covariance with LW shrinkage estimator, reducing estimation
    error especially when n_assets is large relative to n_observations.
    """

    def __init__(self) -> None:
        """Initialize the MinVarianceLW model."""
        super().__init__(name="MPT_LW")
        self.last_shrinkage_intensity = None  # store for reporting

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute minimum variance portfolio weights using Ledoit-Wolf covariance.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns covering the lookback window.
            Shape ``(T, N)`` where *T* is the number of trading days and *N*
            is the number of assets.  Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  All non-negative
            and summing to 1.0.

        Raises
        ------
        ValueError
            If the returns DataFrame has no columns, fewer than 2 rows, or
            if the optimisation fails even after regularisation.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")
        if len(returns) < 2:
            raise ValueError(
                "Need at least 2 return observations to estimate covariance, "
                f"got {len(returns)}."
            )

        # --- Estimate annualised Ledoit-Wolf covariance matrix ---
        cov_matrix, shrinkage = ledoit_wolf_covariance(returns)
        self.last_shrinkage_intensity = shrinkage

        # --- Optimisation setup ---
        w0 = np.full(n_assets, 1.0 / n_assets)  # equal-weight initial guess
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        # --- Solve ---
        result = minimize(
            fun=_portfolio_variance,
            x0=w0,
            args=(cov_matrix,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if not result.success:
            logger.warning(
                "MinVarianceLW optimisation did not converge: %s. "
                "Retrying with ridge regularisation (1e-6 * I).",
                result.message,
            )
            cov_regularised = cov_matrix + 1e-6 * np.eye(n_assets)
            result = minimize(
                fun=_portfolio_variance,
                x0=w0,
                args=(cov_regularised,),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if not result.success:
                raise ValueError(
                    "MinVarianceLW optimisation failed even after "
                    f"regularisation: {result.message}"
                )

        # --- Post-process weights ---
        raw_weights = result.x

        # Clip tiny negatives that can arise from numerical noise
        raw_weights = np.maximum(raw_weights, 0.0)

        # Re-normalise so weights sum to exactly 1.0
        raw_weights = raw_weights / raw_weights.sum()

        weights = pd.Series(raw_weights, index=returns.columns)

        port_var = _portfolio_variance(raw_weights, cov_matrix)
        port_vol = np.sqrt(port_var)
        logger.info(
            "MinVarianceLW portfolio — annualised vol: %.4f, "
            "shrinkage intensity: %.4f, non-zero weights: %d / %d",
            port_vol,
            shrinkage,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
