"""Hierarchical Risk Parity (HRP) implementation from scratch.

Implements the three-step HRP algorithm from Lopez de Prado (2016):

1. **Tree Clustering** -- build a hierarchical tree from an asset distance
   matrix using Ward's linkage (or any other linkage method).
2. **Quasi-Diagonalization** -- reorder the covariance matrix so that
   correlated assets are adjacent, by traversing the dendrogram leaves.
3. **Recursive Bisection** -- allocate weights top-down by splitting
   the ordered asset list in half and distributing weight inversely
   proportional to each sub-cluster's variance.

The design separates the *algorithm* (``HRPBase`` mixin) from the
*model interface* (``HRP`` class that inherits ``BaseModel``).  Enhanced
variants (HRP_MI, HRP_LW, HRP_RMT) can override just the distance or
covariance function while reusing all clustering, seriation, and
bisection logic.

Reference
---------
Lopez de Prado, M. (2016).
    Building Diversified Portfolios that Outperform Out-of-Sample.
    *Journal of Portfolio Management*, 42(4), 59-69.
"""

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from src.covariance import sample_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel

logger = logging.getLogger(__name__)

# Tiny constant to guard against division by zero when computing
# inverse-variance weights for assets with near-zero variance.
_EPSILON = 1e-10


# =============================================================================
# HRPBase -- algorithm mixin (no BaseModel dependency)
# =============================================================================


class HRPBase:
    """Core HRP algorithm: clustering, quasi-diagonalization, recursive bisection.

    This class is a *mixin* that provides the three algorithmic steps as
    standalone methods.  It does **not** inherit from ``BaseModel`` so that
    concrete model classes can combine it with the abstract base via
    multiple inheritance without MRO conflicts.

    Constructor Parameters
    ----------------------
    distance_func : callable, optional
        ``f(returns: pd.DataFrame) -> np.ndarray`` returning a *condensed*
        distance matrix (scipy format).  Defaults to
        :func:`src.distance.correlation_distance`.
    cov_func : callable, optional
        ``f(returns: pd.DataFrame) -> np.ndarray`` returning an annualised
        covariance matrix.  Defaults to
        :func:`src.covariance.sample_covariance`.
    linkage_method : str, optional
        Linkage criterion passed to :func:`scipy.cluster.hierarchy.linkage`.
        Default ``"single"``.  Ward's method requires Euclidean distances;
        ``"single"`` is safer for arbitrary metrics.
    """

    def __init__(
        self,
        distance_func: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
        cov_func: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
        linkage_method: str = "single",
    ) -> None:
        """Initialize HRPBase with pluggable distance and covariance functions.

        Parameters
        ----------
        distance_func:
            Function that takes a returns DataFrame and returns a condensed
            distance matrix.  If None, uses correlation_distance.
        cov_func:
            Function that takes a returns DataFrame and returns an annualised
            covariance matrix (np.ndarray).  If None, uses sample_covariance.
        linkage_method:
            Linkage method for scipy hierarchical clustering.
        """
        self.distance_func = distance_func or correlation_distance
        self.cov_func = cov_func or sample_covariance
        self.linkage_method = linkage_method

    # -----------------------------------------------------------------
    # Step 1: Tree Clustering
    # -----------------------------------------------------------------

    def _tree_clustering(
        self,
        dist_condensed: np.ndarray,
        method: Optional[str] = None,
    ) -> np.ndarray:
        """Build a hierarchical clustering tree from a condensed distance matrix.

        Parameters
        ----------
        dist_condensed:
            Condensed distance matrix of length ``N*(N-1)/2``, as produced
            by :func:`scipy.spatial.distance.squareform` or the project's
            distance functions in ``src.distance``.
        method:
            Linkage method (``'single'``, ``'complete'``, ``'average'``,
            ``'ward'``, etc.).  If None, falls back to ``self.linkage_method``.

        Returns
        -------
        np.ndarray
            Linkage matrix *Z* of shape ``(N-1, 4)`` as documented in
            :func:`scipy.cluster.hierarchy.linkage`.
        """
        if method is None:
            method = self.linkage_method
        Z = linkage(dist_condensed, method=method)
        return Z

    # -----------------------------------------------------------------
    # Step 2: Quasi-Diagonalization (seriation)
    # -----------------------------------------------------------------

    @staticmethod
    def _quasi_diagonalize(link: np.ndarray) -> list[int]:
        """Reorder assets so that correlated assets are adjacent.

        Traverses the dendrogram encoded in the linkage matrix and
        produces a *seriation* -- a permutation of the original asset
        indices such that the reordered covariance matrix is as close
        to block-diagonal as the hierarchical structure allows.

        The algorithm starts from the root of the tree (the last merge
        in the linkage matrix) and recursively expands non-leaf nodes
        until only original asset indices remain.

        Parameters
        ----------
        link:
            Linkage matrix *Z* of shape ``(N-1, 4)``.

        Returns
        -------
        list[int]
            Permutation of asset indices ``[0, N)`` representing the
            quasi-diagonal ordering.
        """
        # Number of original items
        num_items = int(link[-1, 3])

        # Start from the root cluster (last row of linkage matrix).
        # sort_ix holds cluster IDs that we iteratively expand into leaves.
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])

        while sort_ix.max() >= num_items:
            # Re-index so we can insert split children in-place
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)

            # Find entries that are non-leaf clusters (id >= num_items)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values.astype(int) - num_items

            # Replace each non-leaf with its left child
            sort_ix[i] = link[j, 0]

            # Insert right children at adjacent positions
            df0 = pd.Series(link[j, 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])

        return sort_ix.astype(int).tolist()

    # -----------------------------------------------------------------
    # Step 3: Recursive Bisection
    # -----------------------------------------------------------------

    @staticmethod
    def _get_cluster_var(
        cov: np.ndarray,
        cluster_indices: list[int],
    ) -> float:
        """Compute the variance of the inverse-variance portfolio within a cluster.

        Within the cluster, each asset is weighted proportionally to the
        inverse of its marginal variance (diagonal element of the
        covariance sub-matrix).  The cluster variance is then:

        .. math::

            \\sigma_c^2 = \\mathbf{w}^\\top \\Sigma_c \\, \\mathbf{w},
            \\qquad w_i = \\frac{1/\\sigma_{ii}}{\\sum_j 1/\\sigma_{jj}}

        Parameters
        ----------
        cov:
            Full covariance matrix, shape ``(N, N)``.
        cluster_indices:
            Asset indices belonging to this cluster (into the *full* matrix).

        Returns
        -------
        float
            Cluster variance under the inverse-variance intra-cluster allocation.
        """
        cov_sub = cov[np.ix_(cluster_indices, cluster_indices)]
        # Diagonal variances with epsilon guard
        diag_var = np.diag(cov_sub).copy()
        diag_var = np.maximum(diag_var, _EPSILON)
        inv_var = 1.0 / diag_var
        weights = inv_var / inv_var.sum()
        cluster_variance = float(weights @ cov_sub @ weights)
        return cluster_variance

    @staticmethod
    def _recursive_bisection(
        cov: np.ndarray,
        ordered_indices: list[int],
    ) -> np.ndarray:
        """Allocate weights via top-down recursive bisection.

        Starting with all ordered assets and a uniform multiplier of 1.0,
        the algorithm repeatedly:

        1. Splits the current cluster into left and right halves.
        2. Computes each half's cluster variance (using inverse-variance
           intra-cluster weights).
        3. Allocates fraction ``alpha = 1 - V_L / (V_L + V_R)`` to the
           left half and ``1 - alpha`` to the right half.  This gives
           *more* weight to the *less* volatile cluster.
        4. Recurses until reaching individual assets.

        Parameters
        ----------
        cov:
            Full annualised covariance matrix, shape ``(N, N)``.
        ordered_indices:
            Asset indices in quasi-diagonal order (output of
            :meth:`_quasi_diagonalize`).

        Returns
        -------
        np.ndarray
            Weight vector of length ``N``, in *original* asset order.
        """
        n_assets = cov.shape[0]
        weights = np.ones(n_assets)

        # Work queue: each entry is a list of asset indices (in quasi-diag
        # order) that still needs to be split.
        clusters = [ordered_indices]

        while clusters:
            next_clusters = []
            for cluster in clusters:
                if len(cluster) == 1:
                    # Leaf -- nothing to split
                    continue

                # Split into left and right halves
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                # Cluster variances
                var_left = HRPBase._get_cluster_var(cov, left)
                var_right = HRPBase._get_cluster_var(cov, right)

                # Allocation factor: more weight to the lower-variance cluster
                total_var = var_left + var_right
                if total_var < _EPSILON:
                    # Degenerate case: split equally
                    alpha = 0.5
                else:
                    alpha = 1.0 - var_left / total_var

                # Scale the weight multipliers
                weights[left] *= alpha
                weights[right] *= (1.0 - alpha)

                # Queue children for further splitting
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)

            clusters = next_clusters

        return weights

    # -----------------------------------------------------------------
    # Full pipeline (called by subclass get_weights)
    # -----------------------------------------------------------------

    def _compute_hrp_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Run the full HRP pipeline and return portfolio weights.

        Orchestrates the three steps:
        1. Covariance estimation via ``self.cov_func``.
        2. Distance computation via ``self.distance_func``.
        3. Hierarchical clustering.
        4. Quasi-diagonalization.
        5. Recursive bisection.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns, shape ``(T, N)``.
            Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  Non-negative
            and summing to 1.0.
        """
        n_assets = len(returns.columns)
        tickers = returns.columns.tolist()

        # Step 0: Compute covariance and distance matrices
        cov_matrix = self.cov_func(returns)
        # Some cov_funcs (e.g. ledoit_wolf_covariance) return a tuple
        # (cov, shrinkage_intensity). Handle both cases.
        if isinstance(cov_matrix, tuple):
            cov_matrix = cov_matrix[0]

        dist_condensed = self.distance_func(returns)

        logger.debug(
            "HRP pipeline: %d assets, cov shape %s, dist length %d",
            n_assets,
            cov_matrix.shape,
            len(dist_condensed),
        )

        # Step 1: Tree clustering
        Z = self._tree_clustering(dist_condensed)

        # Step 2: Quasi-diagonalization
        ordered_indices = self._quasi_diagonalize(Z)

        logger.debug("Quasi-diagonal order: %s", ordered_indices)

        # Step 3: Recursive bisection
        raw_weights = self._recursive_bisection(cov_matrix, ordered_indices)

        # Post-process: clip tiny negatives, re-normalise
        raw_weights = np.maximum(raw_weights, 0.0)
        weight_sum = raw_weights.sum()
        if weight_sum < _EPSILON:
            # Fallback to equal weight if something went catastrophically wrong
            logger.warning("HRP weights summed to ~0; falling back to equal weight.")
            raw_weights = np.full(n_assets, 1.0 / n_assets)
        else:
            raw_weights = raw_weights / weight_sum

        weights = pd.Series(raw_weights, index=tickers)
        return weights


# =============================================================================
# HRP -- concrete model (standard HRP with sample cov + correlation distance)
# =============================================================================


class HRP(BaseModel, HRPBase):
    """Standard Hierarchical Risk Parity model.

    Uses sample covariance (annualised) and correlation-based distance.
    This is the baseline HRP implementation from Lopez de Prado (2016).

    The algorithm avoids matrix inversion entirely and does not require
    expected return estimates, making it numerically stable and resistant
    to estimation error -- the key advantages over Markowitz-type optimizers.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Initialize the standard HRP model.

        Parameters
        ----------
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="HRP")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute HRP portfolio weights.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns covering the lookback window.
            Shape ``(T, N)`` where *T >= 2* and *N >= 1*.
            Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  All non-negative
            and summing to 1.0.

        Raises
        ------
        ValueError
            If the returns DataFrame has no columns or fewer than 2 rows.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame has no columns (no assets).")
        if len(returns) < 2:
            raise ValueError(
                "Need at least 2 return observations to estimate covariance, "
                f"got {len(returns)}."
            )

        # Single asset: trivial allocation
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        weights = self._compute_hrp_weights(returns)

        # Log summary
        logger.info(
            "HRP portfolio -- non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )

        return weights
