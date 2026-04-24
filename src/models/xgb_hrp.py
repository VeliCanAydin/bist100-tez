"""XGBoost-enhanced Hierarchical Risk Parity (XGB_HRP).

Combines XGBoost return predictions with HRP allocation.  The model:

1. Engineers cross-sectional panel features from the lookback window
   (momentum, volatility, skewness, kurtosis, drawdown, mean-reversion,
   relative strength) -- all strictly backward-looking to avoid look-ahead
   bias.
2. Trains an XGBRegressor on an expanding walk-forward split (80 % train,
   20 % validation with early stopping) to predict 21-day forward returns.
3. Converts predictions into a sigmoid score in (0, 1) that tilts the base
   HRP weights toward assets with a positive outlook.

If XGBoost training fails for any reason, the model falls back silently to
plain HRP weights.

Reference
---------
Lopez de Prado, M. (2016).  Building Diversified Portfolios that Outperform
    Out-of-Sample.  *Journal of Portfolio Management*, 42(4), 59-69.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import RANDOM_SEED
from src.covariance import ledoit_wolf_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)

# Minimum number of panel rows required before we attempt XGBoost training.
# With 30 assets and ~126 usable dates this gives ~3 780 rows -- enough to
# learn a meaningful signal without over-fitting on tiny data.
_MIN_PANEL_ROWS = 500

# The forward return horizon used as the XGBoost target (trading days).
_FORWARD_DAYS = 21


# ============================================================================
# Feature engineering helpers (module-private)
# ============================================================================


def _rolling_max_drawdown(cum_returns: pd.Series, window: int) -> pd.Series:
    """Compute the rolling maximum drawdown over *window* periods.

    Parameters
    ----------
    cum_returns:
        Cumulative return series (1 + r).cumprod().
    window:
        Rolling window length in trading days.

    Returns
    -------
    pd.Series
        Rolling max drawdown (non-positive values; 0 means no drawdown).
    """
    rolling_max = cum_returns.rolling(window, min_periods=window).max()
    drawdown = cum_returns / rolling_max - 1.0
    return drawdown.rolling(window, min_periods=window).min()


# ============================================================================
# XGBHRPModel
# ============================================================================


class XGBHRPModel(BaseModel, HRPBase):
    """XGBoost-enhanced Hierarchical Risk Parity.

    Uses XGBoost to predict forward asset returns, then tilts the base
    HRP allocation toward assets with a positive predicted outlook.

    The XGBoost component is deliberately conservative: fixed hyper-
    parameters, strong regularisation, and early stopping on a temporal
    validation fold.  If training fails the model degrades gracefully
    to standard HRP with Ledoit-Wolf covariance.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Initialize the XGB-HRP model.

        Parameters
        ----------
        linkage_method:
            Linkage method for hierarchical clustering.  Default ``"single"``.
        """
        BaseModel.__init__(self, name="XGB_HRP")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=ledoit_wolf_covariance,
            linkage_method=linkage_method,
        )

        # Fixed XGBoost hyperparameters -- intentionally not tuned at each
        # rebalance to keep runtime manageable and reduce over-fitting risk.
        self._xgb_params: dict = dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            verbosity=0,
        )

    # ----------------------------------------------------------------
    # Feature engineering
    # ----------------------------------------------------------------

    def _engineer_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Build a cross-sectional panel of features from daily returns.

        Each row in the output corresponds to one (date, asset) observation.
        All features at row *t* use data up to and including *t* only.

        Features
        --------
        momentum_21   : cumulative return over the last 21 days
        momentum_63   : cumulative return over the last 63 days
        momentum_126  : cumulative return over the last 126 days
        volatility_21 : rolling 21-day standard deviation
        volatility_63 : rolling 63-day standard deviation
        skewness_63   : rolling 63-day skewness
        kurtosis_63   : rolling 63-day kurtosis
        max_drawdown_63 : max drawdown over last 63 days
        mean_reversion  : (cumulative price / 63-day MA) - 1
        relative_strength : asset 21-day return minus cross-sectional mean

        Parameters
        ----------
        returns:
            DataFrame of daily simple returns, shape ``(T, N)``.

        Returns
        -------
        pd.DataFrame
            Panel with columns = feature names + ``"ticker"`` + ``"date_idx"``
            (integer index into the original time axis).  Rows with any NaN
            features have been dropped.
        """
        tickers = returns.columns.tolist()
        T = len(returns)

        # Cumulative return index (1 + r).cumprod() per asset
        cum_ret = (1.0 + returns).cumprod()

        panels: list[pd.DataFrame] = []

        for ticker in tickers:
            r = returns[ticker]
            cr = cum_ret[ticker]

            feat = pd.DataFrame(index=returns.index)

            # Momentum features -- cumulative return over trailing window
            feat["momentum_21"] = r.rolling(21, min_periods=21).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            feat["momentum_63"] = r.rolling(63, min_periods=63).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            feat["momentum_126"] = r.rolling(126, min_periods=126).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )

            # Volatility features
            feat["volatility_21"] = r.rolling(21, min_periods=21).std()
            feat["volatility_63"] = r.rolling(63, min_periods=63).std()

            # Higher moments
            feat["skewness_63"] = r.rolling(63, min_periods=63).skew()
            feat["kurtosis_63"] = r.rolling(63, min_periods=63).kurt()

            # Max drawdown over trailing 63 days
            feat["max_drawdown_63"] = _rolling_max_drawdown(cr, window=63)

            # Mean reversion: price relative to its 63-day moving average
            ma_63 = cr.rolling(63, min_periods=63).mean()
            feat["mean_reversion"] = cr / ma_63 - 1.0

            # Ticker and date index for later pivoting
            feat["ticker"] = ticker
            feat["date_idx"] = np.arange(T)

            panels.append(feat)

        panel = pd.concat(panels, ignore_index=True)

        # Relative strength: asset's 21-day momentum minus cross-sectional
        # average on the same date -- a pure cross-sectional feature.
        cross_mean = panel.groupby("date_idx")["momentum_21"].transform("mean")
        panel["relative_strength"] = panel["momentum_21"] - cross_mean

        # Drop rows where any feature is NaN (the leading warm-up period).
        feature_cols = [
            "momentum_21", "momentum_63", "momentum_126",
            "volatility_21", "volatility_63",
            "skewness_63", "kurtosis_63",
            "max_drawdown_63", "mean_reversion",
            "relative_strength",
        ]
        panel = panel.dropna(subset=feature_cols).reset_index(drop=True)

        return panel

    # ----------------------------------------------------------------
    # Walk-forward XGBoost training and prediction
    # ----------------------------------------------------------------

    def _train_predict(self, returns: pd.DataFrame) -> Optional[pd.Series]:
        """Train XGBoost on the lookback window and predict next-month returns.

        Walk-forward procedure
        ----------------------
        1. Engineer features for the full lookback window.
        2. Assign target = 21-day forward return for each (date, asset) row.
           Rows in the last 21 days have no target and are reserved for
           prediction only.
        3. Split the labelled rows: first 80 % for training, last 20 % for
           early-stopping validation.
        4. Fit XGBRegressor; predict on the most recent date.

        Parameters
        ----------
        returns:
            DataFrame of daily simple returns, shape ``(T, N)``.

        Returns
        -------
        pd.Series or None
            Predicted next-month return for each ticker (indexed by ticker).
            Returns ``None`` if training cannot proceed (insufficient data,
            XGBoost error, etc.).
        """
        tickers = returns.columns.tolist()
        T = len(returns)

        # ----- 1. Features -----
        panel = self._engineer_features(returns)
        if len(panel) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP: panel has only %d rows (need %d); "
                "falling back to pure HRP.",
                len(panel), _MIN_PANEL_ROWS,
            )
            return None

        feature_cols = [
            "momentum_21", "momentum_63", "momentum_126",
            "volatility_21", "volatility_63",
            "skewness_63", "kurtosis_63",
            "max_drawdown_63", "mean_reversion",
            "relative_strength",
        ]

        # ----- 2. Target: 21-day forward return -----
        # Compute per-asset forward returns from the *returns* DataFrame,
        # then map into the panel via (ticker, date_idx).
        fwd_returns: dict[str, pd.Series] = {}
        for ticker in tickers:
            r = returns[ticker]
            # Forward 21-day cumulative return at date t uses
            # returns from t+1 .. t+21.
            fwd = r.shift(-_FORWARD_DAYS).rolling(_FORWARD_DAYS).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            # shift(-21) then rolling(21) leaves the value at index t
            # corresponding to the product of r[t-20] .. r[t], which after
            # the shift is the product of r[t+1] .. r[t+21].
            # Simpler: just compute directly.
            fwd_simple = pd.Series(np.nan, index=r.index)
            for t in range(T - _FORWARD_DAYS):
                fwd_simple.iloc[t] = (
                    (1 + r.iloc[t + 1 : t + 1 + _FORWARD_DAYS]).prod() - 1
                )
            fwd_returns[ticker] = fwd_simple

        # Map target into panel
        target_values = []
        for _, row in panel.iterrows():
            tk = row["ticker"]
            di = int(row["date_idx"])
            target_values.append(fwd_returns[tk].iloc[di])
        panel["target"] = target_values

        # ----- 3. Split: labelled vs prediction rows -----
        labelled = panel.dropna(subset=["target"]).copy()
        # The "prediction" rows are the most recent date for each ticker.
        max_date_idx = panel["date_idx"].max()
        pred_rows = panel[panel["date_idx"] == max_date_idx].copy()

        if len(labelled) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP: only %d labelled rows (need %d); "
                "falling back to pure HRP.",
                len(labelled), _MIN_PANEL_ROWS,
            )
            return None

        # Temporal split: first 80 % train, last 20 % validation
        labelled = labelled.sort_values("date_idx").reset_index(drop=True)
        split_idx = int(len(labelled) * 0.8)

        X_train = labelled.iloc[:split_idx][feature_cols].values
        y_train = labelled.iloc[:split_idx]["target"].values
        X_val = labelled.iloc[split_idx:][feature_cols].values
        y_val = labelled.iloc[split_idx:]["target"].values

        X_pred = pred_rows[feature_cols].values

        # ----- 4. Train and predict -----
        try:
            model = XGBRegressor(
                **self._xgb_params,
                early_stopping_rounds=20,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            # Log feature importances
            importances = model.feature_importances_
            fi = sorted(
                zip(feature_cols, importances),
                key=lambda x: x[1],
                reverse=True,
            )
            fi_str = ", ".join(f"{name}={imp:.3f}" for name, imp in fi[:5])
            logger.info("XGB_HRP feature importances (top 5): %s", fi_str)

            predictions = model.predict(X_pred)
            pred_series = pd.Series(
                predictions,
                index=pred_rows["ticker"].values,
            )
            return pred_series

        except Exception as exc:
            logger.error(
                "XGB_HRP: XGBoost training failed (%s); "
                "falling back to pure HRP.",
                exc,
            )
            return None

    # ----------------------------------------------------------------
    # Public interface
    # ----------------------------------------------------------------

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute XGB-HRP portfolio weights.

        Procedure
        ---------
        1. Obtain base HRP weights (Ledoit-Wolf covariance, correlation
           distance).
        2. Train XGBoost and obtain predicted next-month returns.
        3. Tilt HRP weights: convert predictions to a sigmoid score in
           (0, 1), multiply each HRP weight by its score, renormalise.
        4. If XGBoost fails, return pure HRP weights.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns, shape ``(T, N)`` where
            ``T >= 2`` and ``N >= 1``.  Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  Non-negative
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

        # Step 2: XGBoost predictions
        preds = self._train_predict(returns)

        if preds is None:
            logger.info(
                "XGB_HRP: using pure HRP weights (XGBoost unavailable)."
            )
            return w_hrp

        # Step 3: Tilt HRP weights by sigmoid-transformed predictions
        # Normalise predictions by their std to get z-scores, then apply
        # the logistic sigmoid so each score lies in (0, 1).
        pred_std = preds.std()
        if pred_std < 1e-12:
            # All predictions are identical -- tilt has no effect
            logger.info(
                "XGB_HRP: predictions have zero variance; "
                "using pure HRP weights."
            )
            return w_hrp

        z_scores = preds / pred_std
        scores = 1.0 / (1.0 + np.exp(-z_scores))  # sigmoid

        # Align tickers (preds may be in a different order)
        tickers = w_hrp.index
        scores = scores.reindex(tickers)

        w_tilted = w_hrp * scores
        w_sum = w_tilted.sum()

        if w_sum < 1e-12:
            logger.warning(
                "XGB_HRP: tilted weights summed to ~0; "
                "falling back to pure HRP."
            )
            return w_hrp

        w_final = w_tilted / w_sum

        logger.info(
            "XGB_HRP portfolio -- non-zero weights: %d / %d, "
            "weight range: [%.6f, %.6f], "
            "max tilt ratio: %.4f",
            int((w_final > 1e-6).sum()),
            n_assets,
            w_final.min(),
            w_final.max(),
            float((w_final / w_hrp).max()),
        )

        return w_final
