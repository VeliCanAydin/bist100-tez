"""Abstract base class for all portfolio optimization models."""

from abc import ABC, abstractmethod

import pandas as pd


class BaseModel(ABC):
    """Base class that all portfolio models must inherit from.

    Subclasses implement :meth:`get_weights` to translate a lookback window
    of historical returns into a set of portfolio weights.
    """

    def __init__(self, name: str) -> None:
        """Initialize the model with a human-readable name.

        Parameters
        ----------
        name:
            Short identifier used in logs and result tables.
        """
        self.name = name

    @abstractmethod
    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Compute target portfolio weights from historical returns.

        Parameters
        ----------
        returns:
            DataFrame of simple daily returns covering the lookback window.
            Shape: (lookback_days, n_stocks). Columns are ticker symbols.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker symbol.  Must satisfy:
            - all values >= 0 (long-only)
            - values sum to 1.0
        """
        pass
