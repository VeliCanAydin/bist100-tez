"""Portföy optimizasyonu için kovaryans matrisi tahmincileri.

Artan karmaşıklıkta üç tahminci sunar:

1. **Örnek kovaryans** — ders kitabındaki MLE tahmincisi.
2. **Ledoit-Wolf küçültme** — yapılandırılmış bir hedefe doğru optimal doğrusal
   küçültme; yüksek boyutlu durumlarda tahmin hatasını azaltır.
3. **Rastgele Matris Teorisi (RMT) filtreleme** — salt gürültü korelasyon
   matrislerinin Marchenko–Pastur dağılımıyla uyumlu özdeğerleri kaldırarak
   yalnızca istatistiksel olarak anlamlı sinyal özdeğerlerini korur.

Tüm tahminciler *günlük basit getirilerden* oluşan ``pd.DataFrame`` kabul eder ve
**yıllıklandırılmış** kovaryans matrisi (günlük × 252) döndürür.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


# =============================================================================
# 1. Örnek kovaryans
# =============================================================================


def sample_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Yıllıklandırılmış örnek kovaryans matrisini hesaplar.

    .. math::

        \\Sigma_{\\text{sample}} = \\frac{252}{T-1} \\sum_{t=1}^{T}
        (\\mathbf{r}_t - \\bar{\\mathbf{r}})(\\mathbf{r}_t - \\bar{\\mathbf{r}})^\\top

    Parameters
    ----------
    returns:
        Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

    Returns
    -------
    np.ndarray
        Yıllıklandırılmış kovaryans matrisi, boyut ``(N, N)``.
    """
    cov = returns.cov().values  # ddof=1 kullanır
    return cov * TRADING_DAYS_PER_YEAR


# =============================================================================
# 2. Ledoit-Wolf küçültme
# =============================================================================


def ledoit_wolf_covariance(
    returns: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf küçültme kovaryans tahmincisini, yıllıklandırılmış olarak hesaplar.

    Ledoit-Wolf tahmincisi optimal dışbükey kombinasyonu hesaplar:

    .. math::

        \\Sigma_{\\text{LW}} = \\alpha \\, F + (1 - \\alpha) \\, S

    burada *S* örnek kovaryansı, *F* yapılandırılmış bir hedeftir (sklearn
    varsayılan olarak ölçeklenmiş birim matrisi kullanır) ve *α* beklenen
    karesel Frobenius kaybını minimize etmek için seçilen küçültme yoğunluğudur.

    Parameters
    ----------
    returns:
        Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

    Returns
    -------
    tuple[np.ndarray, float]
        - Yıllıklandırılmış küçültme kovaryans matrisi, boyut ``(N, N)``.
        - Küçültme yoğunluğu *α* ∈ [0, 1].
    """
    lw = LedoitWolf().fit(returns.values)
    shrinkage = float(lw.shrinkage_)
    cov = lw.covariance_ * TRADING_DAYS_PER_YEAR
    logger.info("Ledoit-Wolf küçültme yoğunluğu: %.4f", shrinkage)
    return cov, shrinkage


# =============================================================================
# 3. Rastgele Matris Teorisi (Marchenko-Pastur) filtreleme
# =============================================================================


def marchenko_pastur_pdf(x: np.ndarray, q: float) -> np.ndarray:
    """Marchenko–Pastur olasılık yoğunluk fonksiyonunu değerlendirir.

    MP dağılımı, i.i.d. Gaussian gürültüden tahmin edilen örnek korelasyon
    matrisinin özdeğer yoğunluğunu açıklar:

    .. math::

        f_{\\text{MP}}(\\lambda) = \\frac{q}{2\\pi\\sigma^2}
        \\frac{\\sqrt{(\\lambda_{+} - \\lambda)(\\lambda - \\lambda_{-})}}
        {\\lambda}

    burada :math:`q = T/N`, :math:`\\lambda_{\\pm} = (1 \\pm 1/\\sqrt{q})^2`
    ve :math:`\\sigma^2 = 1` (korelasyon matrisi).

    Parameters
    ----------
    x:
        Yoğunluğun değerlendirileceği özdeğer ızgarası.
    q:
        T/N oranı (gözlem sayısı / değişken sayısı).

    Returns
    -------
    np.ndarray
        PDF değerleri. [λ₋, λ₊] desteği dışında sıfırdır.
    """
    lambda_max = (1.0 + 1.0 / np.sqrt(q)) ** 2
    lambda_min = (1.0 - 1.0 / np.sqrt(q)) ** 2

    pdf = np.zeros_like(x, dtype=float)
    mask = (x >= lambda_min) & (x <= lambda_max)
    numerator = np.sqrt((lambda_max - x[mask]) * (x[mask] - lambda_min))
    pdf[mask] = q / (2.0 * np.pi) * numerator / x[mask]
    return pdf


def rmt_filtered_covariance(returns: pd.DataFrame) -> np.ndarray:
    """RMT filtrelenmiş (gürültüsüzleştirilmiş) kovaryans matrisini, yıllıklandırılmış olarak hesaplar.

    Prosedür
    --------
    1. Örnek korelasyon matrisi *C*'yi hesapla.
    2. *C* = *V* diag(*λ*) *V*ᵀ şeklinde özayrıştır.
    3. Marchenko–Pastur sınırlarını belirle:

       .. math::

           q = T/N, \\quad
           \\lambda_{+} = (1 + 1/\\sqrt{q})^2, \\quad
           \\lambda_{-} = (1 - 1/\\sqrt{q})^2

    4. [λ₋, λ₊] aralığındaki özdeğerler gürültüdür → ortalamaları ile değiştir.
    5. λ₊ üzerindeki özdeğerler sinyaldir → değiştirmeden bırak.
    6. Temizlenmiş korelasyon matrisini yeniden oluştur ve birim köşegeni yeniden uygula.
    7. Orijinal standart sapmalar aracılığıyla kovaryansa geri dönüştür ve yıllıklandır.

    Parameters
    ----------
    returns:
        Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

    Returns
    -------
    np.ndarray
        Yıllıklandırılmış RMT filtrelenmiş kovaryans matrisi, boyut ``(N, N)``.
    """
    T, N = returns.shape
    q = T / N

    # Sonraki yeniden oluşturma için günlük standart sapmalar
    stds = returns.std(ddof=1).values  # (N,)

    # Örnek korelasyon matrisi
    corr = returns.corr().values  # (N, N)

    # Özayrıştırma (özdeğerler artan sırada)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)

    # Marchenko-Pastur sınırları
    lambda_max = (1.0 + 1.0 / np.sqrt(q)) ** 2
    lambda_min = (1.0 - 1.0 / np.sqrt(q)) ** 2

    logger.info(
        "RMT filtresi: T=%d, N=%d, q=%.2f, MP sınırları=[%.4f, %.4f]",
        T, N, q, lambda_min, lambda_max,
    )

    # Özdeğerleri sınıflandır
    noise_mask = (eigenvalues >= lambda_min) & (eigenvalues <= lambda_max)
    signal_mask = eigenvalues > lambda_max
    below_mask = eigenvalues < lambda_min  # negatif veya çok küçük

    n_signal = int(signal_mask.sum())
    n_noise = int(noise_mask.sum()) + int(below_mask.sum())
    logger.info("RMT filtresi: %d sinyal özdeğeri, %d gürültü özdeğeri", n_signal, n_noise)

    # İzi korumak için gürültü özdeğerlerini ortalamaları ile değiştir
    noise_eigenvalues = eigenvalues[noise_mask | below_mask]
    if len(noise_eigenvalues) > 0:
        noise_mean = noise_eigenvalues.mean()
    else:
        noise_mean = 1.0

    filtered_eigenvalues = eigenvalues.copy()
    filtered_eigenvalues[noise_mask | below_mask] = noise_mean

    # Negatif özdeğer olmamasını sağla (pozitif yarı-kesinlik)
    filtered_eigenvalues = np.maximum(filtered_eigenvalues, 1e-10)

    # Temizlenmiş korelasyon matrisini yeniden oluştur
    corr_clean = eigenvectors @ np.diag(filtered_eigenvalues) @ eigenvectors.T

    # Uygun korelasyon matrisi için birim köşegeni yeniden uygula
    diag_inv_sqrt = 1.0 / np.sqrt(np.diag(corr_clean))
    corr_clean = corr_clean * np.outer(diag_inv_sqrt, diag_inv_sqrt)

    # Tam simetriyi sağla
    corr_clean = (corr_clean + corr_clean.T) / 2.0
    np.fill_diagonal(corr_clean, 1.0)

    # Korelasyonu kovaryansa dönüştür: Σ = diag(σ) × C × diag(σ)
    cov_clean = np.outer(stds, stds) * corr_clean

    # Yıllıklandır
    return cov_clean * TRADING_DAYS_PER_YEAR
