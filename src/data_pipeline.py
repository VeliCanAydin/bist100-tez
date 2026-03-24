"""
Data pipeline for BIST100 portfolio optimization.

Downloads, cleans, and processes BIST100 price data from Yahoo Finance.
All prices are TRY-denominated — no USD conversion.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import (
    BACKTEST_END,
    BACKTEST_START,
    BIST100_TICKERS,
    CACHE_DIR,
    DATA_DIR,
    MIN_HISTORY_DAYS,
    TOP_N_STOCKS,
    LOOKBACK_DAYS,
    REBALANCE_FREQ,
)

logger = logging.getLogger(__name__)

RAW_PRICES_PATH = DATA_DIR / "raw" / "bist100_prices.csv"
RAW_VOLUME_PATH = DATA_DIR / "raw" / "bist100_volume.csv"
PROCESSED_PRICES_PATH = DATA_DIR / "processed" / "prices_clean.csv"
PROCESSED_RETURNS_PATH = DATA_DIR / "processed" / "returns.csv"


def download_raw_prices(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Download adjusted close prices and volume for the given tickers.

    Uses yfinance batch download for efficiency. Tickers that fail to
    download (no data, delisted, etc.) are skipped with a warning.
    Results are saved to data/raw/.

    Parameters
    ----------
    tickers:
        List of Yahoo Finance ticker symbols (e.g. ``["GARAN.IS", "THYAO.IS"]``).
    start:
        Start date string in ``YYYY-MM-DD`` format (inclusive).
    end:
        End date string in ``YYYY-MM-DD`` format (inclusive).

    Returns
    -------
    pd.DataFrame
        DataFrame of adjusted close prices with tickers as columns and
        dates as index.  Volume is saved to disk as a side-effect but not
        returned.
    """
    logger.info("Downloading data for %d tickers from %s to %s", len(tickers), start, end)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame — check ticker list and date range.")

    # yfinance returns a MultiIndex (field, ticker) when multiple tickers
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
        volume = raw["Volume"].copy()
    else:
        # Single ticker edge-case
        prices = raw[["Close"]].copy()
        prices.columns = tickers
        volume = raw[["Volume"]].copy()
        volume.columns = tickers

    # Drop fully-empty columns (tickers with no data at all)
    before = prices.shape[1]
    prices = prices.dropna(axis=1, how="all")
    volume = volume.dropna(axis=1, how="all")
    dropped = before - prices.shape[1]
    if dropped:
        logger.warning("Dropped %d tickers with no data at all.", dropped)

    # Persist raw data
    RAW_PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW_PRICES_PATH)
    volume.to_csv(RAW_VOLUME_PATH)
    logger.info(
        "Saved raw prices (%d tickers, %d rows) to %s",
        prices.shape[1],
        prices.shape[0],
        RAW_PRICES_PATH,
    )

    return prices


def clean_prices(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Drop low-coverage tickers and forward-fill small gaps.

    Steps
    -----
    1. Drop any ticker whose missing-value ratio exceeds 20 %.
    2. Forward-fill gaps of at most 5 consecutive trading days.

    Parameters
    ----------
    prices_df:
        Raw adjusted close prices (dates × tickers).

    Returns
    -------
    pd.DataFrame
        Cleaned prices with the same date index.
    """
    n_rows = len(prices_df)
    missing_ratio = prices_df.isna().mean()
    keep_mask = missing_ratio <= 0.20
    dropped_tickers = keep_mask[~keep_mask].index.tolist()

    if dropped_tickers:
        logger.warning(
            "Dropping %d tickers with >20%% missing values: %s",
            len(dropped_tickers),
            dropped_tickers,
        )

    cleaned = prices_df.loc[:, keep_mask].copy()
    cleaned = cleaned.ffill(limit=5)

    logger.info(
        "clean_prices: %d → %d tickers survived (%d rows)",
        prices_df.shape[1],
        cleaned.shape[1],
        n_rows,
    )
    return cleaned


def compute_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute simple (arithmetic) daily returns.

    Parameters
    ----------
    prices_df:
        Clean adjusted close prices (dates × tickers).

    Returns
    -------
    pd.DataFrame
        Daily simple returns with the first row dropped (which would be NaN).
        Returns are **not** log returns; use ``prices_df.pct_change()``.
    """
    returns = prices_df.pct_change()
    returns = returns.iloc[1:]  # drop first NaN row
    logger.info(
        "compute_returns: %d trading days, %d tickers",
        returns.shape[0],
        returns.shape[1],
    )
    return returns


def select_universe(
    returns_df: pd.DataFrame,
    date: pd.Timestamp,
    lookback: int,
    top_n: int,
) -> list[str]:
    """Select the liquid universe for a given rebalance date.

    Uses average daily dollar volume (price × volume) over the lookback
    window to rank stocks, then returns the ``top_n`` most liquid tickers
    that also have at least ``MIN_HISTORY_DAYS`` of return observations in
    the window.

    Parameters
    ----------
    returns_df:
        Daily simple returns (dates × tickers).
    date:
        Rebalance date.  Only data **strictly before** this date is used to
        avoid look-ahead bias.
    lookback:
        Number of trading days to look back from ``date``.
    top_n:
        Number of tickers to return.

    Returns
    -------
    list[str]
        Ticker symbols for the selected universe (up to ``top_n`` stocks).
    """
    # Slice the lookback window (no look-ahead)
    window_returns = returns_df.loc[:date].iloc[-lookback:]

    # Filter: require at least MIN_HISTORY_DAYS non-NaN returns
    obs_counts = window_returns.notna().sum()
    eligible = obs_counts[obs_counts >= MIN_HISTORY_DAYS].index.tolist()

    if not eligible:
        logger.warning("select_universe: no eligible tickers at %s", date)
        return []

    # Load volume and price data for dollar-volume ranking
    try:
        volume = pd.read_csv(RAW_VOLUME_PATH, index_col=0, parse_dates=True)
        prices = pd.read_csv(RAW_PRICES_PATH, index_col=0, parse_dates=True)
    except FileNotFoundError:
        logger.warning(
            "Volume/price files not found; falling back to return-variance ranking."
        )
        # Fallback: rank by return variance (lower = more stable/liquid proxy)
        eligible_df = window_returns[eligible]
        ranked = eligible_df.std().sort_values().head(top_n)
        return ranked.index.tolist()

    # Restrict to eligible tickers present in volume/price
    available = [t for t in eligible if t in volume.columns and t in prices.columns]
    if not available:
        logger.warning("select_universe: no tickers with volume data at %s", date)
        return eligible[:top_n]

    vol_window = volume.loc[:date].iloc[-lookback:][available]
    px_window = prices.loc[:date].iloc[-lookback:][available]

    # Average daily dollar volume
    dollar_vol = (px_window * vol_window).mean()
    top_tickers = dollar_vol.sort_values(ascending=False).head(top_n).index.tolist()

    logger.debug("select_universe at %s: selected %d tickers", date, len(top_tickers))
    return top_tickers


def get_rebalance_dates(
    returns_df: pd.DataFrame,
    freq: str,
) -> list[pd.Timestamp]:
    """Generate rebalance dates snapped to valid trading days.

    Creates a date range using the given pandas frequency string and snaps
    each generated date to the nearest **forward** trading day that exists
    in ``returns_df.index``.  Dates beyond the returns index are dropped.

    Parameters
    ----------
    returns_df:
        Daily simple returns (dates × tickers).  Its index defines the set
        of valid trading days.
    freq:
        Pandas frequency string, e.g. ``"MS"`` for month-start.

    Returns
    -------
    list[pd.Timestamp]
        Sorted list of rebalance timestamps, each present in the returns
        index.
    """
    trading_days = returns_df.index
    start = trading_days.min()
    end = trading_days.max()

    candidate_dates = pd.date_range(start=start, end=end, freq=freq)
    rebalance_dates = []

    for d in candidate_dates:
        # Find the first valid trading day >= d
        future = trading_days[trading_days >= d]
        if len(future) == 0:
            continue
        rebalance_dates.append(future[0])

    # Deduplicate (in case two candidates snap to the same day)
    rebalance_dates = sorted(set(rebalance_dates))
    logger.info(
        "get_rebalance_dates: %d rebalance dates from %s to %s",
        len(rebalance_dates),
        rebalance_dates[0] if rebalance_dates else "N/A",
        rebalance_dates[-1] if rebalance_dates else "N/A",
    )
    return rebalance_dates


def run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orchestrate the full data pipeline.

    Downloads raw data (or loads from cache), cleans prices, and computes
    returns.  Processed DataFrames are saved to ``data/processed/``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(prices_df, returns_df)`` — clean prices and simple daily returns.
    """
    # Check for cached processed data
    if PROCESSED_PRICES_PATH.exists() and PROCESSED_RETURNS_PATH.exists():
        logger.info("Loading cached processed data from %s", DATA_DIR / "processed")
        prices_df = pd.read_csv(PROCESSED_PRICES_PATH, index_col=0, parse_dates=True)
        returns_df = pd.read_csv(PROCESSED_RETURNS_PATH, index_col=0, parse_dates=True)
        logger.info(
            "Loaded: %d tickers, %d price rows, %d return rows",
            prices_df.shape[1],
            prices_df.shape[0],
            returns_df.shape[0],
        )
        return prices_df, returns_df

    # --- Step 1: Download ---
    if RAW_PRICES_PATH.exists():
        logger.info("Loading raw prices from cache at %s", RAW_PRICES_PATH)
        raw_prices = pd.read_csv(RAW_PRICES_PATH, index_col=0, parse_dates=True)
    else:
        raw_prices = download_raw_prices(BIST100_TICKERS, BACKTEST_START, BACKTEST_END)

    # --- Step 2: Clean ---
    prices_df = clean_prices(raw_prices)

    # --- Step 3: Returns ---
    returns_df = compute_returns(prices_df)

    # --- Persist processed data ---
    PROCESSED_PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices_df.to_csv(PROCESSED_PRICES_PATH)
    returns_df.to_csv(PROCESSED_RETURNS_PATH)
    logger.info("Saved processed data to %s", DATA_DIR / "processed")

    return prices_df, returns_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    prices, returns = run_pipeline()
    print(f"\nPrices shape : {prices.shape}")
    print(f"Returns shape: {returns.shape}")
    print(f"\nDate range   : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"Tickers      : {returns.columns.tolist()}")
