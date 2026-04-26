"""Finansal varlıkların hiyerarşik kümelenmesi için uzaklık metrikleri.

HRP ve ilgili kümeleme tabanlı portföy modellerinin kullandığı iki uzaklık
metriği sunar:

1. **Korelasyon uzaklığı** — Pearson korelasyonundan türetilen bir metrik.
2. **Karşılıklı bilgi uzaklığı** — Doğrusal olmayan bağımlılık yapılarını
   yakalayabilen, normalleştirilmiş karşılıklı bilgiye dayalı doğrusal olmayan metrik.

Her iki fonksiyon da :func:`scipy.cluster.hierarchy.linkage` ile uyumlu
**yoğun uzaklık matrisleri** döndürür.
"""

import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.metrics import mutual_info_score

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Korelasyon uzaklığı
# =============================================================================


def correlation_distance(returns: pd.DataFrame) -> np.ndarray:
    """Korelasyon tabanlı uzaklık matrisini hesaplar.

    *(i, j)* varlık çifti için Pearson korelasyonu ρ_{ij} verildiğinde:

    .. math::

        d_{ij} = \\sqrt{\\tfrac{1}{2}(1 - \\rho_{ij})}

    Bu [0, 1] üzerinde uygun bir metriktir: ρ = 1 iken d = 0 (tam korelasyon),
    ρ = −1 iken d = 1.

    Parameters
    ----------
    returns:
        Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

    Returns
    -------
    np.ndarray
        :func:`scipy.cluster.hierarchy.linkage` ile uyumlu ``N*(N-1)/2``
        uzunluklu yoğun uzaklık matrisi.
    """
    corr = returns.corr().values
    # Sqrt ile sayısal sorunları önlemek için [-1, 1] aralığına kırp
    corr = np.clip(corr, -1.0, 1.0)
    dist_matrix = np.sqrt(0.5 * (1.0 - corr))
    # Tam sıfır köşegen ve simetriyi sağla
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = (dist_matrix + dist_matrix.T) / 2.0
    return squareform(dist_matrix, checks=False)


# =============================================================================
# 2. Karşılıklı bilgi uzaklığı
# =============================================================================


def _discretize(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Tek boyutlu bir diziyi eşit frekanslı (kantil) bölmelere ayırır.

    Parameters
    ----------
    x:
        Sürekli değerler dizisi.
    n_bins:
        Bölme sayısı.

    Returns
    -------
    np.ndarray
        [0, n_bins) aralığında tamsayı bölme etiketleri.
    """
    # Eşit frekanslı bölmeler için kantil tabanlı bölümleme kullan
    bins = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    # np.digitize 1-indeksli döndürür; 0-indeksli'ye kaydır ve kırp
    labels = np.digitize(x, bins[1:-1], right=False)
    return labels


def _entropy(labels: np.ndarray) -> float:
    """Ayrık etiketlerden nat cinsinden Shannon entropisini H(X)'i hesaplar.

    Parameters
    ----------
    labels:
        Bölme etiketleri tamsayı dizisi.

    Returns
    -------
    float
        Shannon entropisi. Dağılım dejenere ise 0.0 döndürür.
    """
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def mutual_information_distance(
    returns: pd.DataFrame,
    n_bins: int = 30,
) -> np.ndarray:
    """Normalleştirilmiş karşılıklı bilgi uzaklık matrisini hesaplar.

    *(i, j)* varlık çifti için:

    1. Günlük getirileri ``n_bins`` eşit frekanslı bölmeye ayır.
    2. :func:`sklearn.metrics.mutual_info_score` kullanarak karşılıklı
       bilgi MI(i, j)'yi hesapla.
    3. Normalleştir:  NMI(i, j) = MI(i, j) / √(H(i) × H(j)).
    4. Uzaklık:   d_{ij} = √(1 − NMI(i, j)²).

    Bu, tam bağımlı seriler için d = 0, bağımsız seriler için d = 1 verir.
    Sqrt içindeki kareleme sonucun uygun bir metrik olmasını sağlar.

    Parameters
    ----------
    returns:
        Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.
    n_bins:
        Ayrıklaştırma için eşit frekanslı bölme sayısı (varsayılan 30).

    Returns
    -------
    np.ndarray
        :func:`scipy.cluster.hierarchy.linkage` ile uyumlu ``N*(N-1)/2``
        uzunluklu yoğun uzaklık matrisi.
    """
    N = returns.shape[1]
    values = returns.values  # (T, N)

    # Tüm sütunları önceden ayrıklaştır
    discretized = np.column_stack(
        [_discretize(values[:, i], n_bins) for i in range(N)]
    )

    # Entropileri önceden hesapla
    entropies = np.array([_entropy(discretized[:, i]) for i in range(N)])

    # Tam uzaklık matrisini oluştur
    dist_matrix = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):
            mi = mutual_info_score(discretized[:, i], discretized[:, j])
            h_i = entropies[i]
            h_j = entropies[j]

            # MI'yı normalleştir
            denom = np.sqrt(h_i * h_j)
            if denom < 1e-12 or mi < 0:
                nmi = 0.0
            else:
                nmi = mi / denom
                nmi = min(nmi, 1.0)  # sayısal taşmayı kırp

            # Uzaklık
            d = np.sqrt(1.0 - nmi ** 2)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return squareform(dist_matrix, checks=False)


# =============================================================================
# Yardımcı
# =============================================================================


def distance_to_square(
    condensed: np.ndarray,
    n: int,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Yoğun uzaklık matrisini etiketlenmiş kare DataFrame'e dönüştürür.

    Parameters
    ----------
    condensed:
        :func:`correlation_distance` veya :func:`mutual_information_distance`
        tarafından üretilen yoğun uzaklık matrisi.
    n:
        Öğe (varlık) sayısı.
    labels:
        Satırlar/sütunlar için ``n`` etiket içeren isteğe bağlı liste
        (örn. ticker sembolleri).

    Returns
    -------
    pd.DataFrame
        Etiketlenmiş eksenli kare uzaklık matrisi.
    """
    square = squareform(condensed)
    if labels is not None:
        return pd.DataFrame(square, index=labels, columns=labels)
    return pd.DataFrame(square)
