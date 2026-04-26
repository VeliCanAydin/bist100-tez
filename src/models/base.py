"""Tüm portföy optimizasyon modelleri için soyut temel sınıf."""

from abc import ABC, abstractmethod

import pandas as pd


class BaseModel(ABC):
    """Tüm portföy modellerinin miras alması gereken temel sınıf.

    Alt sınıflar, geçmiş getirilerin bir geriye bakış penceresini
    portföy ağırlıklarına dönüştürmek için :meth:`get_weights` metodunu uygular.
    """

    def __init__(self, name: str) -> None:
        """Modeli okunabilir bir isimle başlatır.

        Parameters
        ----------
        name:
            Loglarda ve sonuç tablolarında kullanılan kısa tanımlayıcı.
        """
        self.name = name

    @abstractmethod
    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Geçmiş getirilerden hedef portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Geriye bakış penceresini kapsayan basit günlük getiriler DataFrame'i.
            Boyut: (lookback_days, n_stocks). Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Şunları sağlamalıdır:
            - tüm değerler >= 0 (yalnızca uzun pozisyon)
            - değerlerin toplamı 1.0 olmalıdır
        """
        pass
