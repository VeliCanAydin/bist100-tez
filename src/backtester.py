"""Walk-forward backtesting engine for BIST100 portfolio optimization."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from config.settings import (
    LOOKBACK_DAYS,
    REBALANCE_FREQ,
    TOP_N_STOCKS,
    TRANSACTION_COST_BPS,
)
from src.data_pipeline import get_rebalance_dates, select_universe
from src.models.base import BaseModel

logger = logging.getLogger(__name__)


def run_backtest(
    model: BaseModel,
    returns_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run a walk-forward backtest for a given portfolio model.

    At each monthly rebalance date the engine:
    1. Selects the liquid universe (top ``TOP_N_STOCKS`` by dollar volume).
    2. Extracts the lookback window of returns for that universe.
    3. Calls ``model.get_weights()`` to obtain target weights.
    4. Computes turnover and transaction costs.
    5. Simulates daily portfolio returns between rebalance dates, letting
       weights drift with market moves.

    Parameters
    ----------
    model:
        A :class:`~src.models.base.BaseModel` instance implementing
        ``get_weights``.
    returns_df:
        Full daily simple returns DataFrame (dates × tickers).

    Returns
    -------
    dict
        Keys:
        - ``daily_returns`` — pd.Series of portfolio daily returns.
        - ``cumulative_returns`` — pd.Series of cumulative gross returns.
        - ``weights_history`` — pd.DataFrame (rebalance dates × tickers).
        - ``turnover_history`` — pd.Series of turnover at each rebalance.
        - ``transaction_costs`` — pd.Series of cost drag at each rebalance.
    """
    trading_days = returns_df.index
    rebalance_dates = get_rebalance_dates(returns_df, REBALANCE_FREQ)

    # Output containers
    daily_ret_list: list[pd.Series] = []
    weights_rows: dict[pd.Timestamp, pd.Series] = {}
    turnover_rows: dict[pd.Timestamp, float] = {}
    tc_rows: dict[pd.Timestamp, float] = {}

    # Current holdings: ticker -> weight (may drift between rebalances)
    current_weights: pd.Series = pd.Series(dtype=float)

    for i, reb_date in enumerate(tqdm(rebalance_dates, desc=model.name, ncols=80)):
        # ------------------------------------------------------------------
        # 1. Select universe
        # ------------------------------------------------------------------
        universe = select_universe(returns_df, reb_date, LOOKBACK_DAYS, TOP_N_STOCKS)
        if not universe:
            logger.warning("Empty universe at %s — skipping rebalance.", reb_date)
            continue

        # ------------------------------------------------------------------
        # 2. Extract lookback window
        # ------------------------------------------------------------------
        lookback_returns = (
            returns_df[universe].loc[:reb_date].iloc[-LOOKBACK_DAYS:]
        )
        # Drop columns that are all-NaN within the window
        lookback_returns = lookback_returns.dropna(axis=1, how="all")
        universe = lookback_returns.columns.tolist()

        if not universe:
            logger.warning("No usable return data at %s — skipping.", reb_date)
            continue

        # ------------------------------------------------------------------
        # 3. Compute target weights
        # ------------------------------------------------------------------
        try:
            target_weights = model.get_weights(lookback_returns)
            # Sanity-check weights
            if target_weights.isnull().any() or (target_weights < 0).any():
                raise ValueError("Weights contain NaN or negative values.")
            weight_sum = target_weights.sum()
            if abs(weight_sum - 1.0) > 1e-4:
                raise ValueError(f"Weights sum to {weight_sum:.6f}, not 1.0.")
        except Exception as exc:
            logger.warning(
                "model.get_weights() failed at %s (%s) — falling back to equal weights.",
                reb_date,
                exc,
            )
            target_weights = pd.Series(
                1.0 / len(universe), index=universe
            )

        # ------------------------------------------------------------------
        # 4. Handle universe changes — liquidate dropped stocks
        # ------------------------------------------------------------------
        new_universe_set = set(target_weights.index)
        if not current_weights.empty:
            # Align old weights to new universe (dropped stocks → 0)
            old_aligned = current_weights.reindex(target_weights.index).fillna(0.0)
        else:
            old_aligned = pd.Series(0.0, index=target_weights.index)

        # Renormalize old_aligned (accounts for dropped stock weights)
        if old_aligned.sum() > 0:
            old_aligned = old_aligned / old_aligned.sum()

        # ------------------------------------------------------------------
        # 5. Turnover and transaction costs
        # ------------------------------------------------------------------
        turnover = (target_weights - old_aligned).abs().sum()
        tc = turnover * TRANSACTION_COST_BPS / 10_000

        turnover_rows[reb_date] = turnover
        tc_rows[reb_date] = tc
        weights_rows[reb_date] = target_weights

        # ------------------------------------------------------------------
        # 6. Simulate daily returns until the next rebalance
        # ------------------------------------------------------------------
        next_reb = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else None

        # Days in the holding period: from reb_date up to (but not including) next_reb
        holding_start_idx = trading_days.get_loc(reb_date)
        if next_reb is not None and next_reb in trading_days:
            holding_end_idx = trading_days.get_loc(next_reb)
        else:
            holding_end_idx = len(trading_days)

        holding_days = trading_days[holding_start_idx:holding_end_idx]

        # Apply transaction cost drag on the rebalance day itself
        drifting_weights = target_weights.copy()

        for t, day in enumerate(holding_days):
            # Day returns for stocks in universe
            day_returns = returns_df.loc[day, drifting_weights.index].fillna(0.0)

            if t == 0:
                # First day of holding period: subtract transaction cost
                port_ret = float((drifting_weights * day_returns).sum()) - tc
            else:
                port_ret = float((drifting_weights * day_returns).sum())

            daily_ret_list.append(pd.Series([port_ret], index=[day]))

            # Let weights drift with market
            new_values = drifting_weights * (1.0 + day_returns)
            total = new_values.sum()
            if total > 0:
                drifting_weights = new_values / total
            # else keep previous weights (shouldn't happen with reasonable data)

        current_weights = drifting_weights

    if not daily_ret_list:
        raise RuntimeError("Backtest produced no daily returns — check data.")

    daily_returns = pd.concat(daily_ret_list).sort_index()
    # Deduplicate dates (can arise if holding periods overlap edge cases)
    daily_returns = daily_returns[~daily_returns.index.duplicated(keep="first")]

    cumulative_returns = (1.0 + daily_returns).cumprod()

    weights_history = pd.DataFrame(weights_rows).T.fillna(0.0)
    turnover_history = pd.Series(turnover_rows, name="turnover")
    transaction_costs = pd.Series(tc_rows, name="transaction_cost")

    logger.info(
        "Backtest complete for '%s': %d trading days, %.1f%% total return.",
        model.name,
        len(daily_returns),
        (cumulative_returns.iloc[-1] - 1.0) * 100,
    )

    return {
        "daily_returns": daily_returns,
        "cumulative_returns": cumulative_returns,
        "weights_history": weights_history,
        "turnover_history": turnover_history,
        "transaction_costs": transaction_costs,
    }
