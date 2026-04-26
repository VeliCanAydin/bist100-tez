"""Ters Volatilite ağırlıklı portföy modeli.

Her varlık, gerçekleşen volatilitesiyle ters orantılı bir ağırlık alır;
dolayısıyla düşük volatiliteli varlıklar daha büyük paylar elde eder. Bu,
bireysel varlık standart sapmalarının ötesinde kovaryans ya da getiri
tahminine ihtiyaç duymayan basit bir risk temelli yaklaşımdır.

Strateji, minimum varyans portföyünün köşegen bir yaklaşımı olarak
görülebilir: korelasyonları görmezden gelir ama yine de düşük riskli
varlıklara yönelir ve tarihsel olarak eşit ağırlıklamaya göre daha iyi
riske göre düzeltilmiş getiriler sağlar.

Kaynak
------
Kirby, C., & Ostdiek, B. (2012).
    It's All in the Timing: Simple Active Portfolio Strategies that
    Outperform Naive Diversification.  *Journal of Financial and Quantitative
    Analysis*, 47(2), 437-467.
"""

import logging

import numpy as np
import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)

_EPSILON = 1e-10


class InverseVolatility(BaseModel):
    """Ters Volatilite Ağırlıklı. w_i = (1/sigma_i) / sum(1/sigma_j).

    Ağırlıklar, geriye bakış penceresindeki her varlığın gerçekleşen (örnek)
    standart sapmasının tersine orantılıdır. Daha düşük volatiliteli varlıklar
    daha büyük pay alır.
    """

    def __init__(self) -> None:
        """InverseVolatility modelini başlatır."""
        super().__init__(name="IV")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Ters volatilite portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Geriye bakış penceresini kapsayan basit günlük getiriler DataFrame'i.
            Boyut: (lookback_days, n_stocks). Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Tamamı
            negatif olmayan ve toplamı 1.0'a eşit değerlerden oluşur.

        Raises
        ------
        ValueError
            Returns DataFrame'inin sütunu yoksa veya 2'den az satırı varsa
            (standart sapma en az 2 gözlem gerektirir).
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")
        if len(returns) < 2:
            raise ValueError(
                "Volatilite hesaplamak için en az 2 getiri gözlemi gerekli, "
                f"mevcut: {len(returns)}."
            )

        # Gerçekleşen volatilite: varlık başına günlük getirilerin örnek std'si.
        vol = returns.std(ddof=1)

        # Geriye bakış penceresi boyunca sabit fiyata sahip varlıklarda
        # (örn. işlem durması) sıfır veya sıfıra yakın volatilite oluşabilir;
        # sıfıra bölünmeyi önlemek için bu değerleri epsilon ile kırp.
        vol = vol.clip(lower=_EPSILON)

        inv_vol = 1.0 / vol
        weights = inv_vol / inv_vol.sum()

        # Kayan nokta aritmetiğinden sonra toplamın tam olarak 1.0 olmasını sağla.
        weights = weights / weights.sum()

        logger.debug(
            "IV ağırlıkları — vol aralığı: [%.6f, %.6f], ağırlık aralığı: [%.6f, %.6f]",
            vol.min(),
            vol.max(),
            weights.min(),
            weights.max(),
        )
        return weights
