"""Minimum Varyans Portföyü (Global Minimum Varyans, GMV).

Minimum varyans portföyü, Markowitz etkin sınırının en sol noktasını
işgal eder — beklenen getirilere bakılmaksızın en küçük getiri varyansına
sahip, tam yatırılmış uzun-only portföydür.

Matematiksel Formülasyon
------------------------
N varlığa ait yıllık kovaryans matrisi :math:`\\Sigma` verildiğinde şunu çözeriz:

.. math::

    \\min_{\\mathbf{w}} \\quad \\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}

kısıtlar altında:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

Amaç, portföy varyansı :math:`\\sigma_p^2 = \\mathbf{w}^\\top
\\Sigma \\, \\mathbf{w}` 'dır. Problem, doğrusal kısıtlara sahip dışbükey bir
ikinci dereceden program olduğundan SLSQP global optimumu bulmayı garanti eder.

Uygulama Notları
----------------
- Kovaryans :func:`src.covariance.sample_covariance` ile tahmin edilir
  (yıllık örnek kovaryans, günlük cov × 252).
- Başlangıç tahmini: eşit ağırlıklar (1/N).
- Çözücü yakınsamazsa, koşullandırmayı iyileştirmek için kovaryans matrisine
  küçük bir ridge terimi :math:`10^{-6} \\cdot I` eklenir ve optimizasyon
  yeniden denenir.

Kaynak
------
Markowitz, H. (1952).
    Portfolio Selection.  *The Journal of Finance*, 7(1), 77-91.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.covariance import sample_covariance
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


class MinVariance(BaseModel):
    """Global Minimum Varyans Portföyü.

    Getiri varyansını minimize eden uzun-only, tam yatırılmış portföyü
    bulur. Etkin sınırın en sol noktasıdır ve beklenen getiri tahmini
    gerektirmez.
    """

    def __init__(self) -> None:
        """MinVariance modelini başlatır."""
        super().__init__(name="MinVar")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """SLSQP ile minimum varyans portföy ağırlıklarını hesaplar.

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

        # --- Yıllık kovaryans matrisi tahmini ---
        cov_matrix = sample_covariance(returns)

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
                "MinVariance optimizasyonu yakınsamadı: %s. "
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
                    "MinVariance optimizasyonu regularizasyon sonrasında da "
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
            "MinVariance portföyü — yıllık vol: %.4f, "
            "sıfırdan büyük ağırlık: %d / %d",
            port_vol,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
