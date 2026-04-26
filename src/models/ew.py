"""Eşit Ağırlıklı (1/N) portföy modeli.

Eşit ağırlık stratejisi, evrendeki her varlığa eşit pay ayırır ve
getiri ile risk tahminlerini tamamen görmezden gelir. Sadeliğine karşın
DeMiguel, Garlappi & Uppal (2009), ortalama-varyans girdilerindeki tahmin
hatasının teorik çeşitlendirme kazanımlarının önüne geçtiğini ve 1/N'in
örnek dışında yenilmesinin şaşırtıcı derecede zor olduğunu göstermiştir.

Kaynak
------
DeMiguel, V., Garlappi, L., & Uppal, R. (2009).
    Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio
    Strategy?  *The Review of Financial Studies*, 22(5), 1915-1953.
"""

import logging

import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class EqualWeight(BaseModel):
    """Eşit Ağırlıklı (1/N) Portföy. Birincil kıyaslama noktası.

    N varlıktan oluşan evrende her birine 1/N ağırlık atar;
    getiri serilerinin istatistiksel özelliklerinden bağımsızdır.
    """

    def __init__(self) -> None:
        """EqualWeight modelini başlatır."""
        super().__init__(name="EW")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Tüm varlıklar için eşit portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Geriye bakış penceresini kapsayan basit günlük getiriler DataFrame'i.
            Boyut: (lookback_days, n_stocks). Sütunlar ticker sembollerdir.
            Getiri değerleri kullanılmaz; yalnızca sütun indeksi önemlidir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları; her biri
            N varlık sayısı için 1/N değerine eşittir.

        Raises
        ------
        ValueError
            Returns DataFrame'inin sütunu yoksa.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")

        weight = 1.0 / n_assets
        weights = pd.Series(weight, index=returns.columns)

        logger.debug("EW ağırlıkları: 1/%d = %.6f her varlık için", n_assets, weight)
        return weights
