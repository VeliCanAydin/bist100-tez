"""Minimum Variance Portfolio (Global Minimum Variance, GMV).

The minimum variance portfolio occupies the leftmost point on the Markowitz
efficient frontier -- it is the fully-invested long-only portfolio with the
smallest possible return variance, regardless of expected returns.

Mathematical Formulation
------------------------
Given *N* assets with annualised covariance matrix :math:`\\Sigma`, we solve:

.. math::

    \\min_{\\mathbf{w}} \\quad \\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}

subject to:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

The objective is portfolio variance :math:`\\sigma_p^2 = \\mathbf{w}^\\top
\\Sigma \\, \\mathbf{w}`.  Because the problem is a convex quadratic program
with linear constraints, SLSQP is guaranteed to find the global optimum.

Implementation Notes
--------------------
- Covariance is estimated via :func:`src.covariance.sample_covariance`
  (annualised sample covariance, daily cov x 252).
- Initial guess: equal weights (1/N).
- If the solver fails to converge, a small ridge term
  :math:`10^{-6} \\cdot I` is added to the covariance matrix to improve
  conditioning, and the optimisation is retried.

Reference
---------
Markowitz, H. (1952).
    Portfolio Selection.  *The Journal of Finance*, 7(1), 77-91.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.covariance import sample_covariance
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


class MinVariance(BaseModel):
    """Global Minimum Variance Portfolio.

    Finds the long-only, fully-invested portfolio that minimises return
    variance.  This is the leftmost point on the efficient frontier and
    does not require any estimate of expected returns.
    """

    def __init__(self) -> None:
        """Initialize the MinVariance model."""
        super().__init__(name="MinVar")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute minimum variance portfolio weights via SLSQP.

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

        # --- Estimate annualised covariance matrix ---
        cov_matrix = sample_covariance(returns)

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
                "MinVariance optimisation did not converge: %s. "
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
                    "MinVariance optimisation failed even after "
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
            "MinVariance portfolio — annualised vol: %.4f, "
            "non-zero weights: %d / %d",
            port_vol,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
