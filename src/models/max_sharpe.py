"""Maksimum Sharpe Oranlı Portföy (Teğet Portföy).

Teğet portföy, etkin sınır üzerinde risksiz faiz oranından çizilen
doğrunun sınıra teğet olduğu noktadır. Sharpe oranını — birim risk
başına fazla getiriyi — maksimize eder ve Sermaye Varlık Fiyatlama
Modeli (CAPM) varsayımları altında optimal riskli portföydür.

Matematiksel Formülasyon
------------------------
N varlığa ait yıllık ortalama getiri vektörü :math:`\\boldsymbol{\\mu}`
ve yıllık kovaryans matrisi :math:`\\Sigma` verildiğinde şunu çözeriz:

.. math::

    \\max_{\\mathbf{w}} \\quad
    \\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
         {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

kısıtlar altında:

.. math::

    \\sum_{i=1}^{N} w_i = 1, \\qquad w_i \\geq 0 \\; \\forall \\, i

scipy minimize ettiğinden Sharpe oranını negatifleyerek şunu minimize ederiz:

.. math::

    \\min_{\\mathbf{w}} \\quad
    -\\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
          {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

Kenar Durumlar
--------------
- **Tüm** beklenen getiriler negatifse (hiçbir varlığın pozitif yıllık ortalaması
  yoksa) Sharpe'ı maksimize etmek açığa satış pozisyonlarına yönelir. Uzun-only
  olduğumuz için minimum varyans portföyüne geri döneriz.
- Negatif-Sharpe amacı dışbükey olmadığından SLSQP yerel minimuma takılabilir.
  Çözücü ilk denemede yakınsamazsa farklı başlangıç ağırlıklarıyla en fazla
  5 rastgele yeniden deneme yapılır.

Kaynak
------
Sharpe, W. F. (1966).
    Mutual Fund Performance.  *The Journal of Business*, 39(1), 119-138.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config.settings import RISK_FREE_RATE
from src.covariance import sample_covariance
from src.models.base import BaseModel
from src.models.min_variance import MinVariance

logger = logging.getLogger(__name__)

_N_RANDOM_RESTARTS = 5
_EPSILON_VOL = 1e-10  # sıfıra bölünmeyi önlemek için portföy volatilitesi tabanı


def _neg_sharpe(
    weights: np.ndarray,
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    rf: float,
) -> float:
    """Negatif yıllık Sharpe oranını hesaplar.

    .. math::

        -\\text{SR}(\\mathbf{w}) =
        -\\frac{\\mathbf{w}^\\top \\boldsymbol{\\mu} - r_f}
              {\\sqrt{\\mathbf{w}^\\top \\Sigma \\, \\mathbf{w}}}

    Parameters
    ----------
    weights:
        Ağırlık vektörü, boyut ``(N,)``.
    mu:
        Yıllık beklenen getiri vektörü, boyut ``(N,)``.
    cov_matrix:
        Yıllık kovaryans matrisi, boyut ``(N, N)``.
    rf:
        Yıllık risksiz faiz oranı.

    Returns
    -------
    float
        Negatif Sharpe oranı (Sharpe'ı maksimize etmek için bunu minimize ederiz).
    """
    port_return = float(weights @ mu)
    port_var = float(weights @ cov_matrix @ weights)
    port_vol = np.sqrt(max(port_var, _EPSILON_VOL))
    return -(port_return - rf) / port_vol


class MaxSharpe(BaseModel):
    """Maksimum Sharpe Oranlı (Teğet) Portföy.

    Yıllık Sharpe oranını maksimize eden uzun-only, tam yatırılmış
    portföyü bulur. Tüm beklenen getiriler negatif olduğunda MinVariance'a
    geri döner.
    """

    def __init__(self) -> None:
        """MaxSharpe modelini başlatır."""
        super().__init__(name="MaxSR")

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """SLSQP ile maksimum Sharpe oranlı portföy ağırlıklarını hesaplar.

        Prosedür:

        1. Yıllık beklenen getirileri şu şekilde tahmin et:
           :math:`\\hat{\\mu} = \\bar{r}_{\\text{daily}} \\times 252`.
        2. Yıllık kovaryansı örnek kovaryansıyla tahmin et.
        3. Tüm beklenen getiriler negatifse MinVariance'a geri dön.
        4. SLSQP ile negatif Sharpe oranını minimize et.
        5. Yakınsamazsa Dirichlet dağılımından çekilen en fazla 5 rastgele
           başlangıç ağırlığı vektörüyle yeniden dene.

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
            tüm yeniden denemelerden sonra optimizasyon başarısız olursa.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")
        if len(returns) < 2:
            raise ValueError(
                "Parametre tahmini için en az 2 getiri gözlemi gerekli, "
                f"mevcut: {len(returns)}."
            )

        # --- Yıllık beklenen getiriler ---
        mu = returns.mean().values * 252  # (N,)

        # --- Kenar durum: tüm beklenen getiriler negatif ---
        if np.all(mu < 0):
            logger.warning(
                "%d varlığın tamamının yıllık beklenen getirisi negatif. "
                "MinVariance portföyüne geri dönülüyor.",
                n_assets,
            )
            return MinVariance().get_weights(returns)

        # --- Yıllık kovaryans matrisi ---
        cov_matrix = sample_covariance(returns)
        rf = RISK_FREE_RATE

        # --- Optimizasyon kurulumu ---
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        # --- İlk deneme: eşit ağırlıklı başlangıç ---
        w0 = np.full(n_assets, 1.0 / n_assets)
        best_result = minimize(
            fun=_neg_sharpe,
            x0=w0,
            args=(mu, cov_matrix, rf),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        # --- İlk deneme yakınsamadıysa rastgele yeniden denemeler ---
        if not best_result.success:
            logger.warning(
                "MaxSharpe başlangıç optimizasyonu yakınsamadı: %s. "
                "%d rastgele yeniden deneme yapılıyor.",
                best_result.message,
                _N_RANDOM_RESTARTS,
            )
            rng = np.random.default_rng(42)
            for i in range(_N_RANDOM_RESTARTS):
                # Dirichlet(1,...,1) simpleks üzerinde düzgün rastgele ağırlıklar verir
                w0_rand = rng.dirichlet(np.ones(n_assets))
                result_i = minimize(
                    fun=_neg_sharpe,
                    x0=w0_rand,
                    args=(mu, cov_matrix, rf),
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={"maxiter": 1000, "ftol": 1e-12},
                )
                if result_i.success and result_i.fun < best_result.fun:
                    best_result = result_i
                    logger.info(
                        "Rastgele deneme %d/%d çözümü iyileştirdi "
                        "(neg_sharpe=%.6f).",
                        i + 1,
                        _N_RANDOM_RESTARTS,
                        result_i.fun,
                    )
                    break  # iyi bir çözüm bulundu, erken dur

            if not best_result.success:
                logger.warning(
                    "MaxSharpe optimizasyonu %d denemeden sonra yakınsamadı. "
                    "Bulunan en iyi sonuç kullanılıyor (neg_sharpe=%.6f).",
                    _N_RANDOM_RESTARTS,
                    best_result.fun,
                )

        # --- Son işlem: ağırlıklar ---
        raw_weights = best_result.x

        # Sayısal gürültüden kaynaklanan küçük negatifleri kırp
        raw_weights = np.maximum(raw_weights, 0.0)

        # Ağırlıkların toplamının tam olarak 1.0 olması için yeniden normalleştir
        raw_weights = raw_weights / raw_weights.sum()

        weights = pd.Series(raw_weights, index=returns.columns)

        # Tanı logları
        port_ret = float(raw_weights @ mu)
        port_vol = np.sqrt(float(raw_weights @ cov_matrix @ raw_weights))
        sharpe = (port_ret - rf) / port_vol if port_vol > 0 else 0.0
        logger.info(
            "MaxSharpe portföyü — yıllık getiri: %.4f, vol: %.4f, "
            "Sharpe: %.4f, sıfırdan büyük ağırlık: %d / %d",
            port_ret,
            port_vol,
            sharpe,
            int((weights > 1e-6).sum()),
            n_assets,
        )

        return weights
