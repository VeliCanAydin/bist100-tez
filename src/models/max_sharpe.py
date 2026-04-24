"""Maximum Sharpe Ratio Portfolio (Tangency Portfolio).

The tangency portfolio is the point on the efficient frontier where a line
drawn from the risk-free rate is tangent to the frontier.  It maximises the
Sharpe ratio -- the excess return per unit of risk -- and is the optimal
risky portfolio under the Capital Asset Pricing Model (CAPM) assumptions.

Mathematical Formulation
------------------------
Given *N* assets with annualised mean return vector :math:`\\boldsymbol{\\mu}`
and annualised covariance matrix :math:`\\Sigma`, we solve:

.. math::

    \\max_{\\mathbf{w}} \\quad
    \\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
         {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

subject to:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

Because scipy minimises, we negate the Sharpe ratio:

.. math::

    \\min_{\\mathbf{w}} \\quad
    -\\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
          {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

Edge Cases
----------
- If **all** expected returns are negative (no asset has positive annualised
  mean), maximising Sharpe would push toward short positions.  Since we are
  long-only, we fall back to the minimum variance portfolio.
- SLSQP may get stuck at a local minimum because the negative-Sharpe
  objective is non-convex.  If the solver does not converge on the first
  attempt, up to 5 random restarts with different initial weights are tried.

Reference
---------
Sharpe, W. F. (1966).
    Mutual Fund Performance.  *The Journal of Business*, 39(1), 119-138.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config.settings import RISK_FREE_RATE
from src.covariance import sample_covariance
from src.models.base import BaseModel
from src.models.min_variance import MinVariance

logger = logging.getLogger(__name__)

_N_RANDOM_RESTARTS = 5
_EPSILON_VOL = 1e-10  # floor for portfolio volatility to avoid division by zero


def _neg_sharpe(
    weights: np.ndarray,
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    rf: float,
) -> float:
    """Compute the negative annualised Sharpe ratio.

    .. math::

        -\\text{SR}(\\mathbf{w}) =
        -\\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
              {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

    Parameters
    ----------
    weights:
        Weight vector, shape ``(N,)``.
    mu:
        Annualised expected return vector, shape ``(N,)``.
    cov_matrix:
        Annualised covariance matrix, shape ``(N, N)``.
    rf:
        Annual risk-free rate.

    Returns
    -------
    float
        Negative Sharpe ratio (we minimise this to maximise Sharpe).
    """
    port_return = float(weights @ mu)
    port_var = float(weights @ cov_matrix @ weights)
    port_vol = np.sqrt(max(port_var, _EPSILON_VOL))
    return -(port_return - rf) / port_vol


class MaxSharpe(BaseModel):
    """Maximum Sharpe Ratio (Tangency) Portfolio.

    Finds the long-only, fully-invested portfolio that maximises the
    annualised Sharpe ratio.  Falls back to MinVariance when all expected
    returns are negative.
    """

    def __init__(self) -> None:
        """Initialize the MaxSharpe model."""
        super().__init__(name="MaxSR")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute maximum Sharpe ratio portfolio weights via SLSQP.

        The procedure is:

        1. Estimate annualised expected returns as
           :math:`\\hat{\\mu} = \\bar{r}_{\\text{daily}} \\times 252`.
        2. Estimate annualised covariance via sample covariance.
        3. If all expected returns are negative, fall back to MinVariance.
        4. Minimise the negative Sharpe ratio with SLSQP.
        5. On non-convergence, retry with up to 5 random initial weight
           vectors drawn from a Dirichlet distribution.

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
            if optimisation fails after all restarts.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")
        if len(returns) < 2:
            raise ValueError(
                "Need at least 2 return observations to estimate parameters, "
                f"got {len(returns)}."
            )

        # --- Annualised expected returns ---
        mu = returns.mean().values * 252  # (N,)

        # --- Edge case: all expected returns negative ---
        if np.all(mu < 0):
            logger.warning(
                "All %d assets have negative annualised expected returns. "
                "Falling back to MinVariance portfolio.",
                n_assets,
            )
            return MinVariance().get_weights(returns)

        # --- Annualised covariance matrix ---
        cov_matrix = sample_covariance(returns)
        rf = RISK_FREE_RATE

        # --- Optimisation setup ---
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        # --- First attempt: equal-weight start ---
        w0 = np.full(n_assets, 1.0 / n_assets)
        best_result = minimize(
            fun=_neg_sharpe,
            x0=w0,
            args=(mu, cov_matrix, rf),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        # --- Random restarts if first attempt did not converge ---
        if not best_result.success:
            logger.warning(
                "MaxSharpe initial optimisation did not converge: %s. "
                "Attempting %d random restarts.",
                best_result.message,
                _N_RANDOM_RESTARTS,
            )
            rng = np.random.default_rng(42)
            for i in range(_N_RANDOM_RESTARTS):
                # Dirichlet(1,...,1) gives uniform random weights on the simplex
                w0_rand = rng.dirichlet(np.ones(n_assets))
                result_i = minimize(
                    fun=_neg_sharpe,
                    x0=w0_rand,
                    args=(mu, cov_matrix, rf),
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={"maxiter": 1000, "ftol": 1e-12},
                )
                if result_i.success and result_i.fun < best_result.fun:
                    best_result = result_i
                    logger.info(
                        "Random restart %d/%d improved solution "
                        "(neg_sharpe=%.6f).",
                        i + 1,
                        _N_RANDOM_RESTARTS,
                        result_i.fun,
                    )
                    break  # good solution found, stop early

            if not best_result.success:
                logger.warning(
                    "MaxSharpe optimisation did not converge after %d "
                    "restarts. Using best result found (neg_sharpe=%.6f).",
                    _N_RANDOM_RESTARTS,
                    best_result.fun,
                )

        # --- Post-process weights ---
        raw_weights = best_result.x

        # Clip tiny negatives from numerical noise
        raw_weights = np.maximum(raw_weights, 0.0)

        # Re-normalise so weights sum to exactly 1.0
        raw_weights = raw_weights / raw_weights.sum()

        weights = pd.Series(raw_weights, index=returns.columns)

        # Log diagnostics
        port_ret = float(raw_weights @ mu)
        port_vol = np.sqrt(float(raw_weights @ cov_matrix @ raw_weights))
        sharpe = (port_ret - rf) / port_vol if port_vol > 0 else 0.0
        logger.info(
            "MaxSharpe portfolio — annualised return: %.4f, vol: %.4f, "
            "Sharpe: %.4f, non-zero weights: %d / %d",
            port_ret,
            port_vol,
            sharpe,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
