"""Covariance matrix estimators for portfolio optimization.

Provides three estimators of increasing sophistication:

1. **Sample covariance** — the textbook MLE estimator.
2. **Ledoit-Wolf shrinkage** — optimal linear shrinkage toward a structured target,
   reducing estimation error in high-dimensional settings.
3. **Random Matrix Theory (RMT) filtering** — removes eigenvalues consistent with
   the Marchenko–Pastur distribution of pure-noise correlation matrices, keeping
   only statistically significant signal eigenvalues.

All estimators accept a ``pd.DataFrame`` of *daily simple returns* and return an
**annualised** covariance matrix (daily × 252).
"""

import logging

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


# =============================================================================
# 1. Sample covariance
# =============================================================================


def sample_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Compute the annualised sample covariance matrix.

    .. math::

        \\Sigma_{\\text{sample}} = \\frac{252}{T-1} \\sum_{t=1}^{T}
        (\\mathbf{r}_t - \\bar{\\mathbf{r}})(\\mathbf{r}_t - \\bar{\\mathbf{r}})^\\top

    Parameters
    ----------
    returns:
        DataFrame of daily simple returns, shape ``(T, N)``.

    Returns
    -------
    np.ndarray
        Annualised covariance matrix, shape ``(N, N)``.
    """
    cov = returns.cov().values  # uses ddof=1
    return cov * TRADING_DAYS_PER_YEAR


# =============================================================================
# 2. Ledoit-Wolf shrinkage
# =============================================================================


def ledoit_wolf_covariance(
    returns: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Compute the Ledoit-Wolf shrinkage covariance estimator, annualised.

    The Ledoit-Wolf estimator computes the optimal convex combination:

    .. math::

        \\Sigma_{\\text{LW}} = \\alpha \\, F + (1 - \\alpha) \\, S

    where *S* is the sample covariance, *F* is a structured target (by default
    sklearn uses the scaled identity), and *α* is the shrinkage intensity chosen
    to minimise expected squared Frobenius loss.

    Parameters
    ----------
    returns:
        DataFrame of daily simple returns, shape ``(T, N)``.

    Returns
    -------
    tuple[np.ndarray, float]
        - Annualised shrinkage covariance matrix, shape ``(N, N)``.
        - Shrinkage intensity *α* ∈ [0, 1].
    """
    lw = LedoitWolf().fit(returns.values)
    shrinkage = float(lw.shrinkage_)
    cov = lw.covariance_ * TRADING_DAYS_PER_YEAR
    logger.info("Ledoit-Wolf shrinkage intensity: %.4f", shrinkage)
    return cov, shrinkage


# =============================================================================
# 3. Random Matrix Theory (Marchenko-Pastur) filtering
# =============================================================================


def marchenko_pastur_pdf(x: np.ndarray, q: float) -> np.ndarray:
    """Evaluate the Marchenko–Pastur probability density function.

    The MP distribution describes the eigenvalue density of a sample
    correlation matrix estimated from i.i.d. Gaussian noise:

    .. math::

        f_{\\text{MP}}(\\lambda) = \\frac{q}{2\\pi\\sigma^2}
        \\frac{\\sqrt{(\\lambda_{+} - \\lambda)(\\lambda - \\lambda_{-})}}
        {\\lambda}

    where :math:`q = T/N`, :math:`\\lambda_{\\pm} = (1 \\pm 1/\\sqrt{q})^2`,
    and :math:`\\sigma^2 = 1` (correlation matrix).

    Parameters
    ----------
    x:
        Eigenvalue grid at which to evaluate the density.
    q:
        Ratio T/N (number of observations / number of variables).

    Returns
    -------
    np.ndarray
        PDF values.  Zero outside the support [λ₋, λ₊].
    """
    lambda_max = (1.0 + 1.0 / np.sqrt(q)) ** 2
    lambda_min = (1.0 - 1.0 / np.sqrt(q)) ** 2

    pdf = np.zeros_like(x, dtype=float)
    mask = (x >= lambda_min) & (x <= lambda_max)
    numerator = np.sqrt((lambda_max - x[mask]) * (x[mask] - lambda_min))
    pdf[mask] = q / (2.0 * np.pi) * numerator / x[mask]
    return pdf


def rmt_filtered_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Compute the RMT-filtered (denoised) covariance matrix, annualised.

    Procedure
    ---------
    1. Compute the sample correlation matrix *C*.
    2. Eigendecompose *C* = *V* diag(*λ*) *V*ᵀ.
    3. Determine Marchenko–Pastur bounds:

       .. math::

           q = T/N, \\quad
           \\lambda_{+} = (1 + 1/\\sqrt{q})^2, \\quad
           \\lambda_{-} = (1 - 1/\\sqrt{q})^2

    4. Eigenvalues in [λ₋, λ₊] are noise → replace with their mean.
    5. Eigenvalues above λ₊ are signal → keep unchanged.
    6. Reconstruct the cleaned correlation matrix and re-impose unit diagonal.
    7. Convert back to covariance via original standard deviations and annualise.

    Parameters
    ----------
    returns:
        DataFrame of daily simple returns, shape ``(T, N)``.

    Returns
    -------
    np.ndarray
        Annualised RMT-filtered covariance matrix, shape ``(N, N)``.
    """
    T, N = returns.shape
    q = T / N

    # Standard deviations (daily) for later reconstruction
    stds = returns.std(ddof=1).values  # (N,)

    # Sample correlation matrix
    corr = returns.corr().values  # (N, N)

    # Eigendecompose (eigenvalues in ascending order)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)

    # Marchenko-Pastur bounds
    lambda_max = (1.0 + 1.0 / np.sqrt(q)) ** 2
    lambda_min = (1.0 - 1.0 / np.sqrt(q)) ** 2

    logger.info(
        "RMT filter: T=%d, N=%d, q=%.2f, MP bounds=[%.4f, %.4f]",
        T, N, q, lambda_min, lambda_max,
    )

    # Classify eigenvalues
    noise_mask = (eigenvalues >= lambda_min) & (eigenvalues <= lambda_max)
    signal_mask = eigenvalues > lambda_max
    below_mask = eigenvalues < lambda_min  # negative or very small

    n_signal = int(signal_mask.sum())
    n_noise = int(noise_mask.sum()) + int(below_mask.sum())
    logger.info("RMT filter: %d signal eigenvalues, %d noise eigenvalues", n_signal, n_noise)

    # Replace noise eigenvalues with their average to preserve the trace
    noise_eigenvalues = eigenvalues[noise_mask | below_mask]
    if len(noise_eigenvalues) > 0:
        noise_mean = noise_eigenvalues.mean()
    else:
        noise_mean = 1.0

    filtered_eigenvalues = eigenvalues.copy()
    filtered_eigenvalues[noise_mask | below_mask] = noise_mean

    # Ensure no negative eigenvalues (positive semi-definiteness)
    filtered_eigenvalues = np.maximum(filtered_eigenvalues, 1e-10)

    # Reconstruct cleaned correlation matrix
    corr_clean = eigenvectors @ np.diag(filtered_eigenvalues) @ eigenvectors.T

    # Re-impose unit diagonal for a proper correlation matrix
    diag_inv_sqrt = 1.0 / np.sqrt(np.diag(corr_clean))
    corr_clean = corr_clean * np.outer(diag_inv_sqrt, diag_inv_sqrt)

    # Ensure exact symmetry
    corr_clean = (corr_clean + corr_clean.T) / 2.0
    np.fill_diagonal(corr_clean, 1.0)

    # Convert correlation back to covariance: Σ = diag(σ) × C × diag(σ)
    cov_clean = np.outer(stds, stds) * corr_clean

    # Annualise
    return cov_clean * TRADING_DAYS_PER_YEAR
