"""Ledoit-Wolf Küçültme Kovaryansı ile Minimum Varyans Portföyü.

Standart MinVariance modeliyle aynı amaca sahiptir (etkin sınırın en sol
noktası), ancak örnek kovaryans matrisini Ledoit-Wolf küçültme tahmincisiyle
değiştirir. Bu, varlık sayısının gözlem sayısına göre büyük olduğu durumlarda
tahmin hatasını azaltarak daha kararlı örnek dışı portföy ağırlıkları üretir.

Matematiksel Formülasyon
------------------------
Optimizasyonda kullanılan kovaryans matrisi şöyledir:

.. math::

    \\Sigma_{\\text{LW}} = \\alpha \\, F + (1 - \\alpha) \\, S

burada *S* örnek kovaryansı, *F* yapılandırılmış bir hedef (ölçeklenmiş
birim matris) ve :math:`\\alpha` beklenen karesel Frobenius kaybını minimize
etmek için seçilen küçültme yoğunluğudur.

Portföy problemi şu hale gelir:

.. math::

    \\min_{\\mathbf{w}} \\quad \\mathbf{w}^\\top \\Sigma_{\\text{LW}} \\, \\mathbf{w}

kısıtlar altında:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

Uygulama Notları
----------------
- Kovaryans :func:`src.covariance.ledoit_wolf_covariance` ile tahmin edilir.
- Optimizasyon, uzun-only ve tam yatırılmış kısıtlarla scipy SLSQP kullanır.
- Çözücü yakınsamazsa küçük bir ridge terimi eklenerek yeniden denenir
  (MinVariance ile aynı yedek mantık).
- Küçültme yoğunluğu sonraki analiz/raporlama için saklanır.

Kaynaklar
---------
Ledoit, O. & Wolf, M. (2004).
    A well-conditioned estimator for large-dimensional covariance matrices.
    *Journal of Multivariate Analysis*, 88(2), 365-411.

Markowitz, H. (1952).
    Portfolio Selection.  *The Journal of Finance*, 7(1), 77-91.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.covariance import ledoit_wolf_covariance
from src.models.base import BaseModel

logger = logging.getLogger(__name__)


def _portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Yıllık portföy varyansını hesaplar.

    .. math::

        \\sigma_p^2 = \\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}

    Parameters
    ----------
    weights:
        Ağırlık vektörü, boyut ``(N,)``.
    cov_matrix:
        Yıllık kovaryans matrisi, boyut ``(N, N)``.

    Returns
    -------
    float
        Portföy varyansı (yıllıklandırılmış).
    """
    return float(weights @ cov_matrix @ weights)


class MinVarianceLW(BaseModel):
    """MPT Minimum Varyans + Ledoit-Wolf Küçültme Kovaryansı.

    Örnek kovaryansı LW küçültme tahmincisiyle değiştirir; özellikle
    n_assets'in n_observations'a göre büyük olduğu durumlarda tahmin
    hatasını azaltır.
    """

    def __init__(self) -> None:
        """MinVarianceLW modelini başlatır."""
        super().__init__(name="MPT_LW")
        self.last_shrinkage_intensity = None  # raporlama için sakla

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Ledoit-Wolf kovaryansı kullanarak minimum varyans portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Geriye bakış penceresini kapsayan basit günlük getiriler DataFrame'i.
            Boyut ``(T, N)``; *T* işlem günü sayısı, *N* varlık sayısıdır.
            Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Tamamı
            negatif olmayan ve toplamı 1.0'a eşit değerlerden oluşur.

        Raises
        ------
        ValueError
            Returns DataFrame'inin sütunu yoksa, 2'den az satırı varsa ya da
            regularizasyon sonrasında bile optimizasyon başarısız olursa.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")
        if len(returns) < 2:
            raise ValueError(
                "Kovaryans tahmini için en az 2 getiri gözlemi gerekli, "
                f"mevcut: {len(returns)}."
            )

        # --- Yıllık Ledoit-Wolf kovaryans matrisi tahmini ---
        cov_matrix, shrinkage = ledoit_wolf_covariance(returns)
        self.last_shrinkage_intensity = shrinkage

        # --- Optimizasyon kurulumu ---
        w0 = np.full(n_assets, 1.0 / n_assets)  # eşit ağırlıklı başlangıç tahmini
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        # --- Çöz ---
        result = minimize(
            fun=_portfolio_variance,
            x0=w0,
            args=(cov_matrix,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if not result.success:
            logger.warning(
                "MinVarianceLW optimizasyonu yakınsamadı: %s. "
                "Ridge regularizasyonuyla yeniden deneniyor (1e-6 * I).",
                result.message,
            )
            cov_regularised = cov_matrix + 1e-6 * np.eye(n_assets)
            result = minimize(
                fun=_portfolio_variance,
                x0=w0,
                args=(cov_regularised,),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if not result.success:
                raise ValueError(
                    "MinVarianceLW optimizasyonu regularizasyon sonrasında da "
                    f"başarısız oldu: {result.message}"
                )

        # --- Son işlem: ağırlıklar ---
        raw_weights = result.x

        # Sayısal gürültüden kaynaklanan küçük negatifleri kırp
        raw_weights = np.maximum(raw_weights, 0.0)

        # Ağırlıkların toplamının tam olarak 1.0 olması için yeniden normalleştir
        raw_weights = raw_weights / raw_weights.sum()

        weights = pd.Series(raw_weights, index=returns.columns)

        port_var = _portfolio_variance(raw_weights, cov_matrix)
        port_vol = np.sqrt(port_var)
        logger.info(
            "MinVarianceLW portföyü — yıllık vol: %.4f, "
            "küçültme yoğunluğu: %.4f, sıfırdan büyük ağırlık: %d / %d",
            port_vol,
            shrinkage,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
