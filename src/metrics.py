"""Performance and risk metrics for portfolio backtests.

All metrics are computed from scratch — no quantstats or empyrical.
Returns are assumed to be simple (arithmetic) daily returns in TRY.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from config.settings import RISK_FREE_RATE

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


# =============================================================================
# Core metric functions
# =============================================================================


def total_return(daily_returns: pd.Series) -> float:
    """Compute total cumulative return over the full period.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        Total return as a decimal (e.g. 0.50 for 50 %).
    """
    return float((1.0 + daily_returns).prod() - 1.0)


def cagr(daily_returns: pd.Series) -> float:
    """Compute Compound Annual Growth Rate.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        CAGR as a decimal.
    """
    n = len(daily_returns)
    if n == 0:
        return float("nan")
    total = float((1.0 + daily_returns).prod())
    years = n / TRADING_DAYS_PER_YEAR
    if years <= 0 or total <= 0:
        return float("nan")
    return float(total ** (1.0 / years) - 1.0)


# ``annual_return`` is an alias for cagr.
annual_return = cagr


def annual_volatility(daily_returns: pd.Series) -> float:
    """Annualised standard deviation of daily returns.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        Annualised volatility as a decimal.
    """
    if len(daily_returns) < 2:
        return float("nan")
    return float(daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(daily_returns: pd.Series) -> float:
    """Compute the maximum peak-to-trough drawdown.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        Maximum drawdown as a negative decimal (e.g. -0.30 for -30 %).
    """
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.cummax()
    drawdowns = cum / rolling_peak - 1.0
    return float(drawdowns.min())


def max_drawdown_duration_days(daily_returns: pd.Series) -> int:
    """Compute the longest drawdown duration in trading days.

    Duration is measured from the last equity peak to recovery (or end of
    series if recovery never occurs).

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    int
        Number of trading days in the longest drawdown period.
    """
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.cummax()
    in_drawdown = cum < rolling_peak

    max_dur = 0
    current_dur = 0
    for flag in in_drawdown:
        if flag:
            current_dur += 1
            max_dur = max(max_dur, current_dur)
        else:
            current_dur = 0
    return int(max_dur)


def calmar_ratio(daily_returns: pd.Series) -> float:
    """Compute the Calmar ratio (CAGR / |Max Drawdown|).

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        Calmar ratio, or NaN if max drawdown is zero.
    """
    _cagr = cagr(daily_returns)
    _mdd = max_drawdown(daily_returns)
    if _mdd == 0 or np.isnan(_mdd):
        return float("nan")
    return float(_cagr / abs(_mdd))


def var_95(daily_returns: pd.Series) -> float:
    """Value at Risk at the 95 % confidence level (historical simulation).

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        VaR as a negative decimal (e.g. -0.02 means -2 % daily loss).
    """
    if len(daily_returns) == 0:
        return float("nan")
    return float(np.percentile(daily_returns, 5))


def cvar_95(daily_returns: pd.Series) -> float:
    """Conditional Value at Risk (Expected Shortfall) at 95 % confidence.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.

    Returns
    -------
    float
        CVaR as a negative decimal.
    """
    if len(daily_returns) == 0:
        return float("nan")
    cutoff = var_95(daily_returns)
    tail = daily_returns[daily_returns <= cutoff]
    if len(tail) == 0:
        return cutoff
    return float(tail.mean())


def downside_deviation(
    daily_returns: pd.Series,
    target: float = 0.0,
) -> float:
    """Annualised downside deviation below ``target``.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.
    target:
        Minimum acceptable return (default 0.0).

    Returns
    -------
    float
        Annualised downside deviation.
    """
    excess = daily_returns - target
    negative_excess = excess[excess < 0]
    if len(negative_excess) == 0:
        return 0.0
    return float(np.sqrt((negative_excess ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """Annualised Sharpe ratio.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.
    risk_free_rate:
        Annualised risk-free rate (default from settings).

    Returns
    -------
    float
        Sharpe ratio, or NaN if volatility is zero.
    """
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = daily_returns - rf_daily
    vol = excess.std(ddof=1)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    return float(excess.mean() / vol * np.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """Annualised Sortino ratio.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.
    risk_free_rate:
        Annualised risk-free rate.

    Returns
    -------
    float
        Sortino ratio, or NaN if downside deviation is zero.
    """
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    ann_excess = (daily_returns.mean() - rf_daily) * TRADING_DAYS_PER_YEAR
    dd = downside_deviation(daily_returns, target=rf_daily)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(ann_excess / dd)


def information_ratio(
    daily_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Annualised Information Ratio relative to a benchmark.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.
    benchmark_returns:
        Series of simple daily benchmark returns.  Will be aligned by index.

    Returns
    -------
    float
        Information ratio, or NaN if tracking error is zero.
    """
    aligned_port, aligned_bench = daily_returns.align(benchmark_returns, join="inner")
    active = aligned_port - aligned_bench
    te = active.std(ddof=1)
    if te == 0 or np.isnan(te):
        return float("nan")
    return float(active.mean() / te * np.sqrt(TRADING_DAYS_PER_YEAR))


def avg_turnover(turnover_history: pd.Series) -> float:
    """Average one-way turnover per rebalance.

    Parameters
    ----------
    turnover_history:
        Series of turnover values (one per rebalance date).

    Returns
    -------
    float
        Mean one-way turnover as a decimal.
    """
    if len(turnover_history) == 0:
        return float("nan")
    return float(turnover_history.mean())


def effective_n(weights: pd.Series) -> float:
    """Effective number of independent bets (1 / HHI).

    Parameters
    ----------
    weights:
        Portfolio weights (must sum to 1.0).

    Returns
    -------
    float
        Effective N.  Ranges from 1 (fully concentrated) to N (equal weight).
    """
    w = weights.dropna()
    w = w[w > 0]
    hhi = float((w ** 2).sum())
    if hhi == 0:
        return float("nan")
    return float(1.0 / hhi)


# =============================================================================
# Rolling metrics
# =============================================================================


def compute_rolling_metrics(
    daily_returns: pd.Series,
    window: int = 252,
) -> pd.DataFrame:
    """Compute rolling Sharpe ratio, volatility, and drawdown.

    Parameters
    ----------
    daily_returns:
        Series of simple daily portfolio returns.
    window:
        Rolling window in trading days (default 252 = 1 year).

    Returns
    -------
    pd.DataFrame
        Columns: ``rolling_sharpe``, ``rolling_vol``, ``rolling_drawdown``.
        Index matches ``daily_returns.index``.  First ``window-1`` rows are NaN.
    """
    rf_daily = (1.0 + RISK_FREE_RATE) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    rolling_mean = daily_returns.rolling(window).mean()
    rolling_std = daily_returns.rolling(window).std(ddof=1)

    # Rolling Sharpe
    with np.errstate(invalid="ignore", divide="ignore"):
        rolling_sharpe = (
            (rolling_mean - rf_daily) / rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    # Rolling volatility (annualised)
    rolling_vol = rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Rolling max drawdown
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.rolling(window, min_periods=1).max()
    rolling_dd = cum / rolling_peak - 1.0

    return pd.DataFrame(
        {
            "rolling_sharpe": rolling_sharpe,
            "rolling_vol": rolling_vol,
            "rolling_drawdown": rolling_dd,
        },
        index=daily_returns.index,
    )


# =============================================================================
# Summary table
# =============================================================================


def compute_metrics(
    backtest_result: dict,
    benchmark_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Compute the full set of metrics from a backtest result dict.

    Parameters
    ----------
    backtest_result:
        Output dict from :func:`~src.backtester.run_backtest`.
    benchmark_returns:
        Optional benchmark daily returns for information ratio.

    Returns
    -------
    dict[str, float]
        Mapping of metric name to value.
    """
    dr = backtest_result["daily_returns"]
    to = backtest_result["turnover_history"]
    wh = backtest_result["weights_history"]

    # Average effective N across rebalances
    avg_eff_n = float(wh.apply(effective_n, axis=1).mean()) if not wh.empty else float("nan")

    metrics: dict[str, float] = {
        "total_return": total_return(dr),
        "cagr": cagr(dr),
        "annual_return": annual_return(dr),
        "annual_volatility": annual_volatility(dr),
        "max_drawdown": max_drawdown(dr),
        "max_drawdown_duration_days": float(max_drawdown_duration_days(dr)),
        "calmar_ratio": calmar_ratio(dr),
        "var_95": var_95(dr),
        "cvar_95": cvar_95(dr),
        "downside_deviation": downside_deviation(dr),
        "sharpe_ratio": sharpe_ratio(dr),
        "sortino_ratio": sortino_ratio(dr),
        "avg_turnover": avg_turnover(to),
        "avg_effective_n": avg_eff_n,
    }

    if benchmark_returns is not None:
        metrics["information_ratio"] = information_ratio(dr, benchmark_returns)

    return metrics


def generate_summary_table(
    results_dict: dict[str, dict],
    benchmark_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Build a formatted summary DataFrame suitable for the thesis table.

    Parameters
    ----------
    results_dict:
        Mapping of model name → backtest result dict (from
        :func:`~src.backtester.run_backtest`).
    benchmark_returns:
        Optional benchmark daily returns for information ratio.

    Returns
    -------
    pd.DataFrame
        Rows = metrics, columns = model names.  Numeric formatting applied.
    """
    all_metrics: dict[str, dict[str, float]] = {}
    for model_name, result in results_dict.items():
        all_metrics[model_name] = compute_metrics(result, benchmark_returns)

    df = pd.DataFrame(all_metrics)

    # Human-readable row labels
    label_map = {
        "total_return": "Total Return",
        "cagr": "CAGR",
        "annual_return": "Annual Return",
        "annual_volatility": "Annual Volatility",
        "max_drawdown": "Max Drawdown",
        "max_drawdown_duration_days": "Max DD Duration (days)",
        "calmar_ratio": "Calmar Ratio",
        "var_95": "VaR 95%",
        "cvar_95": "CVaR 95%",
        "downside_deviation": "Downside Deviation",
        "sharpe_ratio": "Sharpe Ratio",
        "sortino_ratio": "Sortino Ratio",
        "information_ratio": "Information Ratio",
        "avg_turnover": "Avg Turnover",
        "avg_effective_n": "Avg Effective N",
    }
    df.index = [label_map.get(idx, idx) for idx in df.index]
    return df
