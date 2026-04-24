"""Distance metrics for hierarchical clustering of financial assets.

Provides two distance metrics used by HRP and related clustering-based
portfolio models:

1. **Correlation distance** — a metric derived from Pearson correlation.
2. **Mutual information distance** — a non-linear metric based on normalised
   mutual information, capable of capturing non-linear dependence structures.

Both functions return **condensed distance matrices** compatible with
:func:`scipy.cluster.hierarchy.linkage`.
"""

import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.metrics import mutual_info_score

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Correlation distance
# =============================================================================


def correlation_distance(returns: pd.DataFrame) -> np.ndarray:
    """Compute the correlation-based distance matrix.

    For each pair of assets *(i, j)* with Pearson correlation ρ_{ij}:

    .. math::

        d_{ij} = \\sqrt{\\tfrac{1}{2}(1 - \\rho_{ij})}

    This is a proper metric on [0, 1]:  d = 0 when ρ = 1 (perfectly correlated),
    d = 1 when ρ = −1.

    Parameters
    ----------
    returns:
        DataFrame of daily simple returns, shape ``(T, N)``.

    Returns
    -------
    np.ndarray
        Condensed distance matrix of length ``N*(N-1)/2``, compatible with
        :func:`scipy.cluster.hierarchy.linkage`.
    """
    corr = returns.corr().values
    # Clip to [-1, 1] to avoid numerical issues with sqrt
    corr = np.clip(corr, -1.0, 1.0)
    dist_matrix = np.sqrt(0.5 * (1.0 - corr))
    # Ensure exact zero diagonal and symmetry
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = (dist_matrix + dist_matrix.T) / 2.0
    return squareform(dist_matrix, checks=False)


# =============================================================================
# 2. Mutual information distance
# =============================================================================


def _discretize(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize a 1-D array into equal-frequency (quantile) bins.

    Parameters
    ----------
    x:
        Array of continuous values.
    n_bins:
        Number of bins.

    Returns
    -------
    np.ndarray
        Integer bin labels in [0, n_bins).
    """
    # Use quantile-based binning for equal-frequency bins
    bins = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    # np.digitize returns 1-indexed; shift to 0-indexed and clip
    labels = np.digitize(x, bins[1:-1], right=False)
    return labels


def _entropy(labels: np.ndarray) -> float:
    """Compute Shannon entropy H(X) in nats from discrete labels.

    Parameters
    ----------
    labels:
        Integer array of bin labels.

    Returns
    -------
    float
        Shannon entropy. Returns 0.0 if the distribution is degenerate.
    """
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def mutual_information_distance(
    returns: pd.DataFrame,
    n_bins: int = 30,
) -> np.ndarray:
    """Compute the normalised mutual information distance matrix.

    For each pair of assets *(i, j)*:

    1. Discretize daily returns into ``n_bins`` equal-frequency bins.
    2. Compute mutual information MI(i, j) using
       :func:`sklearn.metrics.mutual_info_score`.
    3. Normalise:  NMI(i, j) = MI(i, j) / √(H(i) × H(j)).
    4. Distance:   d_{ij} = √(1 − NMI(i, j)²).

    This yields d = 0 for perfectly dependent series and d = 1 for independent
    series.  The squaring inside the sqrt ensures the result is a proper metric.

    Parameters
    ----------
    returns:
        DataFrame of daily simple returns, shape ``(T, N)``.
    n_bins:
        Number of equal-frequency bins for discretization (default 30).

    Returns
    -------
    np.ndarray
        Condensed distance matrix of length ``N*(N-1)/2``, compatible with
        :func:`scipy.cluster.hierarchy.linkage`.
    """
    N = returns.shape[1]
    values = returns.values  # (T, N)

    # Pre-discretize all columns
    discretized = np.column_stack(
        [_discretize(values[:, i], n_bins) for i in range(N)]
    )

    # Pre-compute entropies
    entropies = np.array([_entropy(discretized[:, i]) for i in range(N)])

    # Build full distance matrix
    dist_matrix = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):
            mi = mutual_info_score(discretized[:, i], discretized[:, j])
            h_i = entropies[i]
            h_j = entropies[j]

            # Normalise MI
            denom = np.sqrt(h_i * h_j)
            if denom < 1e-12 or mi < 0:
                nmi = 0.0
            else:
                nmi = mi / denom
                nmi = min(nmi, 1.0)  # clip numerical overshoot

            # Distance
            d = np.sqrt(1.0 - nmi ** 2)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return squareform(dist_matrix, checks=False)


# =============================================================================
# Utility
# =============================================================================


def distance_to_square(
    condensed: np.ndarray,
    n: int,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Convert a condensed distance matrix to a labelled square DataFrame.

    Parameters
    ----------
    condensed:
        Condensed distance matrix from :func:`correlation_distance` or
        :func:`mutual_information_distance`.
    n:
        Number of items (assets).
    labels:
        Optional list of ``n`` labels for rows/columns (e.g. ticker symbols).

    Returns
    -------
    pd.DataFrame
        Square distance matrix with labelled axes.
    """
    square = squareform(condensed)
    if labels is not None:
        return pd.DataFrame(square, index=labels, columns=labels)
    return pd.DataFrame(square)
