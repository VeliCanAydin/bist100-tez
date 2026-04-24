"""HRP with Hidden Markov Model regime detection (HRP_REGIME).

Combines Hierarchical Risk Parity allocation with a Gaussian HMM that
detects whether the market is in a *calm* or *crisis* regime based on
aggregate market returns and rolling volatility.

Strategy
--------
1. Compute base HRP weights using sample covariance and correlation distance.
2. Estimate the current market regime via a Gaussian HMM fitted on the
   equal-weighted market return proxy (features: daily return + 21-day
   rolling volatility).
3. If the HMM identifies a *crisis* regime (the regime with higher mean
   volatility), tilt weights defensively toward lower-volatility assets
   using an inverse-volatility adjustment.
4. If the HMM identifies a *calm* regime, use the base HRP weights as-is.
5. If HMM fitting fails (convergence issues, insufficient data), fall back
   gracefully to the base HRP weights.

HMMs are initialization-sensitive.  The fitting procedure runs 5 random
initialisations and keeps the model with the highest log-likelihood.

Reference
---------
Hamilton, J. D. (1989).  A New Approach to the Economic Analysis of
    Nonstationary Time Series and the Business Cycle.
    *Econometrica*, 57(2), 357-384.

Lopez de Prado, M. (2016).  Building Diversified Portfolios that
    Outperform Out-of-Sample.  *Journal of Portfolio Management*, 42(4),
    59-69.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from config.settings import RANDOM_SEED
from src.covariance import sample_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)

# Number of random HMM initialisations to try.
_N_HMM_INITS = 5

# Minimum number of observations required to fit the HMM.
# With a 21-day rolling volatility feature the first 20 observations are
# NaN, so we need at least ~42 usable rows to train anything meaningful.
_MIN_OBS_FOR_HMM = 42

# Small constant to avoid division by zero in volatility adjustments.
_EPSILON = 1e-10


class HRPRegime(BaseModel, HRPBase):
    """HRP with Hidden Markov Model regime-aware weight adjustment.

    In calm markets the model trusts the diversification properties of HRP
    and uses the base weights directly.  In crisis markets (detected by the
    HMM as the regime with higher average volatility) the model tilts
    weights away from high-volatility assets using an inverse-volatility
    power adjustment, producing a more defensive allocation.

    The HMM operates on the *aggregate* market signal (equal-weighted
    cross-sectional average of asset returns), not on individual stocks.
    This avoids over-fitting the regime label to any single name.
    """

    def __init__(
        self,
        n_regimes: int = 2,
        linkage_method: str = "single",
    ) -> None:
        """Initialize the HRP-Regime model.

        Parameters
        ----------
        n_regimes:
            Number of hidden states in the Gaussian HMM.  Default ``2``
            (calm and crisis).
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_REGIME")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )
        self.n_regimes = n_regimes
        # Store per-date regime labels for later visualisation.
        self.regime_labels_: Optional[np.ndarray] = None

    # -----------------------------------------------------------------
    # HMM fitting
    # -----------------------------------------------------------------

    def _fit_hmm(
        self,
        market_returns: pd.Series,
    ) -> tuple[int, dict, GaussianHMM]:
        """Fit a Gaussian HMM on the aggregate market signal.

        The feature matrix has two columns:
        - The daily market return (equal-weighted average across assets).
        - The 21-day rolling standard deviation of that return series.

        Five random initialisations are tried and the model with the
        highest log-likelihood on the training data is retained.

        Parameters
        ----------
        market_returns:
            Equal-weighted daily return of the market proxy.

        Returns
        -------
        current_regime : int
            Regime label (0 or 1) at the last observation.
        regime_params : dict
            ``{"crisis_regime": int, "means": np.ndarray,
              "vols": np.ndarray}`` describing which regime index
            corresponds to the crisis state.
        model : GaussianHMM
            The fitted HMM instance.

        Raises
        ------
        RuntimeError
            If none of the random initialisations converge.
        """
        # --- Build feature matrix ---
        rolling_vol = market_returns.rolling(21, min_periods=21).std()
        features = pd.DataFrame({
            "return": market_returns,
            "rolling_vol": rolling_vol,
        }).dropna()

        if len(features) < _MIN_OBS_FOR_HMM:
            raise RuntimeError(
                f"Only {len(features)} observations available after "
                f"computing rolling volatility (need >= {_MIN_OBS_FOR_HMM})."
            )

        X = features.values  # shape (n_obs, 2)

        # --- Try multiple random initialisations ---
        best_model: Optional[GaussianHMM] = None
        best_score = -np.inf

        for init_idx in range(_N_HMM_INITS):
            try:
                hmm = GaussianHMM(
                    n_components=self.n_regimes,
                    covariance_type="full",
                    n_iter=200,
                    random_state=RANDOM_SEED + init_idx,
                )
                hmm.fit(X)
                score = hmm.score(X)

                if score > best_score:
                    best_score = score
                    best_model = hmm

            except Exception as exc:
                logger.debug(
                    "HRP_REGIME: HMM init %d failed: %s", init_idx, exc
                )
                continue

        if best_model is None:
            raise RuntimeError(
                "HRP_REGIME: all HMM initialisations failed to converge."
            )

        logger.debug(
            "HRP_REGIME: best HMM log-likelihood = %.2f "
            "(out of %d initialisations)",
            best_score,
            _N_HMM_INITS,
        )

        # --- Decode states ---
        state_sequence = best_model.predict(X)
        self.regime_labels_ = state_sequence
        current_regime = int(state_sequence[-1])

        # --- Identify crisis regime ---
        # The crisis regime is the one with higher mean rolling volatility.
        # The second feature column (index 1) is rolling_vol.
        regime_mean_vols = np.array([
            best_model.means_[k, 1] for k in range(self.n_regimes)
        ])
        crisis_regime = int(np.argmax(regime_mean_vols))

        regime_params = {
            "crisis_regime": crisis_regime,
            "means": best_model.means_,
            "vols": regime_mean_vols,
        }

        return current_regime, regime_params, best_model

    # -----------------------------------------------------------------
    # Regime-aware weight adjustment
    # -----------------------------------------------------------------

    @staticmethod
    def _adjust_for_regime(
        base_weights: pd.Series,
        returns: pd.DataFrame,
        regime: int,
        regime_params: dict,
    ) -> pd.Series:
        """Adjust HRP weights based on the detected market regime.

        In the **crisis** regime, weights are tilted toward lower-volatility
        assets using a square-root inverse-volatility adjustment:

        .. math::

            \\text{adj}_i = \\left(\\frac{\\tilde{\\sigma}}{\\sigma_i}\\right)^{0.5}

        where :math:`\\tilde{\\sigma}` is the median asset volatility and
        :math:`\\sigma_i` is asset *i*'s standard deviation.  This dampens
        allocation to the most volatile names without completely zeroing
        them out.

        In the **calm** regime, the base HRP weights are returned unchanged.

        Parameters
        ----------
        base_weights:
            HRP weights indexed by ticker symbol.
        returns:
            DataFrame of daily simple returns covering the lookback window.
        regime:
            Current regime label (integer).
        regime_params:
            Dictionary with key ``"crisis_regime"`` identifying which
            label corresponds to crisis.

        Returns
        -------
        pd.Series
            Adjusted portfolio weights, non-negative and summing to 1.0.
        """
        crisis_regime = regime_params["crisis_regime"]

        if regime != crisis_regime:
            # Calm regime -- use base weights as-is
            return base_weights

        # Crisis regime -- apply inverse-volatility tilt
        asset_vols = returns.std()
        median_vol = asset_vols.median()

        # Guard against near-zero individual volatilities
        safe_vols = asset_vols.clip(lower=_EPSILON)

        # Square-root dampened adjustment
        adjustment = (median_vol / safe_vols) ** 0.5
        w_adjusted = base_weights * adjustment

        # Renormalise to sum to 1
        w_sum = w_adjusted.sum()
        if w_sum < _EPSILON:
            logger.warning(
                "HRP_REGIME: adjusted weights summed to ~0; "
                "falling back to base HRP weights."
            )
            return base_weights

        w_adjusted = w_adjusted / w_sum
        return w_adjusted

    # -----------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute regime-aware HRP portfolio weights.

        Procedure
        ---------
        1. Compute base HRP weights from the lookback window.
        2. Build the market return proxy (equal-weighted cross-sectional
           mean of all asset returns).
        3. Fit the Gaussian HMM to detect the current market regime.
        4. If crisis regime is detected, adjust weights defensively by
           tilting toward lower-volatility assets.
        5. If calm regime is detected, use base HRP weights unchanged.
        6. If HMM fitting fails, fall back to base HRP weights and log
           a warning.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns, shape ``(T, N)`` where
            ``T >= 2`` and ``N >= 1``.  Columns are ticker symbols.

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
                f"Need at least 2 return observations, got {len(returns)}."
            )
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        # Step 1: Base HRP weights
        w_hrp = self._compute_hrp_weights(returns)

        # Step 2: Market return proxy (equal-weighted average)
        market_returns = returns.mean(axis=1)

        # Step 3: Fit HMM and detect regime
        try:
            current_regime, regime_params, hmm_model = self._fit_hmm(
                market_returns
            )
        except Exception as exc:
            logger.warning(
                "HRP_REGIME: HMM fitting failed (%s); "
                "using base HRP weights.",
                exc,
            )
            return w_hrp

        # Log regime information
        crisis_regime = regime_params["crisis_regime"]
        regime_label = "CRISIS" if current_regime == crisis_regime else "CALM"
        logger.info(
            "HRP_REGIME: detected %s regime (state=%d, crisis_state=%d)",
            regime_label,
            current_regime,
            crisis_regime,
        )

        # Log regime volatility characteristics
        for k in range(self.n_regimes):
            label = "crisis" if k == crisis_regime else "calm"
            logger.info(
                "HRP_REGIME: regime %d (%s) -- mean_return=%.6f, "
                "mean_rolling_vol=%.6f",
                k,
                label,
                regime_params["means"][k, 0],
                regime_params["means"][k, 1],
            )

        # Log transition probabilities
        try:
            transmat = hmm_model.transmat_
            logger.info(
                "HRP_REGIME: transition matrix:\n%s",
                np.array2string(transmat, precision=4, suppress_small=True),
            )
        except AttributeError:
            pass

        # Step 4/5: Adjust weights based on regime
        w_final = self._adjust_for_regime(
            w_hrp, returns, current_regime, regime_params
        )

        logger.info(
            "HRP_REGIME portfolio -- regime=%s, non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f]",
            regime_label,
            int((w_final > 1e-6).sum()),
            n_assets,
            w_final.min(),
            w_final.max(),
        )

        return w_final
