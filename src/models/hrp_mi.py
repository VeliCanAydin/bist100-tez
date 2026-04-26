"""Karşılıklı Bilgi mesafeli HRP.

Standart Pearson korelasyon mesafesini, varlık getiri serileri arasındaki
doğrusal olmayan bağımlılıkları yakalayan normalleştirilmiş karşılıklı
bilgi tabanlı bir metrikle değiştirir. Kovaryans tahmincisi ve ağırlık
dağıtım mantığı temel HRP ile aynı kalır.
"""

import logging

import pandas as pd

from src.covariance import sample_covariance
from src.distance import mutual_information_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)


class HRPMI(BaseModel, HRPBase):
    """Kümeleme için karşılıklı bilgi mesafesi kullanan HRP.

    Karşılıklı bilgi, Pearson korelasyonunun kaçırdığı doğrusal olmayan
    bağımlılık yapılarını yakalar ve potansiyel olarak daha bilgilendirici
    bir hiyerarşik ağaç üretir. Özyinelemeli ikiye bölmede kullanılan
    kovaryans matrisi yine standart örnek kovaryansıdır.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """HRP-MI modelini başlatır.

        Parameters
        ----------
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_MI")
        HRPBase.__init__(
            self,
            distance_func=mutual_information_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """HRP-MI portföy ağırlıklarını hesaplar.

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
            "HRP_MI portföyü -- sıfırdan büyük ağırlık: %d / %d, "
            "ağırlık aralığı: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )
        return weights
