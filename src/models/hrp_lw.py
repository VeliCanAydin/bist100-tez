"""Ledoit-Wolf kovaryans küçültmeli HRP.

Kümeleme için standart korelasyon mesafesini kullanır; ancak özyinelemeli
ikiye bölme adımında örnek kovaryans matrisini Ledoit-Wolf küçültme
tahmincisiyle değiştirir. Bu, varlık sayısının geriye bakış penceresine
göre büyük olduğu durumlarda tahmin hatasını azaltarak daha kararlı
ağırlık dağılımları üretir.
"""

import logging

import pandas as pd

from src.covariance import ledoit_wolf_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)


class HRPLW(BaseModel, HRPBase):
    """Bisection için Ledoit-Wolf küçültme kovaryansı kullanan HRP.

    Kümeleme hiyerarşisi temel HRP ile aynıdır (korelasyon mesafesi),
    ancak özyinelemeli ikiye bölmeye beslenen kovaryans matrisi, optimal
    doğrusal küçültme kullanarak daha kararlı ağırlık dağılımları üretir.

    Not: ``ledoit_wolf_covariance`` ``(cov, shrinkage_intensity)`` döndürür.
    ``HRPBase._compute_hrp_weights`` demeti otomatik olarak açar.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """HRP-LW modelini başlatır.

        Parameters
        ----------
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_LW")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=ledoit_wolf_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """HRP-LW portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Basit günlük getiriler DataFrame'i, boyut ``(T, N)``.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")
        if len(returns) < 2:
            raise ValueError(
                f"En az 2 getiri gözlemi gerekli, mevcut: {len(returns)}."
            )
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        weights = self._compute_hrp_weights(returns)
        logger.info(
            "HRP_LW portföyü -- sıfırdan büyük ağırlık: %d / %d, "
            "ağırlık aralığı: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )
        return weights
