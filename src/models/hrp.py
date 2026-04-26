"""Sıfırdan Hiyerarşik Risk Paritesi (HRP) uygulaması.

Lopez de Prado (2016)'dan üç adımlı HRP algoritmasını uygular:

1. **Ağaç Kümeleme** -- Bir varlık uzaklık matrisinden Ward bağlantısı
   (veya başka bir bağlantı yöntemi) kullanarak hiyerarşik bir ağaç inşa eder.
2. **Yarı-Köşegenleştirme** -- Korelasyonlu varlıkların komşu olmasını sağlamak
   için dendrogram yapraklarını gezerek kovaryans matrisini yeniden sıralar.
3. **Özyinelemeli İkiye Bölme** -- Her alt kümenin varyansıyla ters orantılı
   şekilde ağırlık dağıtarak sıralı varlık listesini yukarıdan aşağıya böler.

Tasarım, *algoritmayı* (``HRPBase`` karışımı) *model arayüzünden*
(``BaseModel``'den türeyen ``HRP`` sınıfı) ayırır. Gelişmiş varyantlar
(HRP_MI, HRP_LW, HRP_RMT) tüm kümeleme, serileme ve ikiye bölme mantığını
yeniden kullanarak yalnızca mesafe veya kovaryans fonksiyonunu ezer.

Kaynak
------
Lopez de Prado, M. (2016).
    Building Diversified Portfolios that Outperform Out-of-Sample.
    *Journal of Portfolio Management*, 42(4), 59-69.
"""

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from src.covariance import sample_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel

logger = logging.getLogger(__name__)

# Yakın sıfır varyanslı varlıklar için ters-varyans ağırlıkları hesaplanırken
# sıfıra bölünmeyi önlemek için küçük sabit.
_EPSILON = 1e-10


# =============================================================================
# HRPBase -- algoritma karışımı (BaseModel bağımlılığı yok)
# =============================================================================


class HRPBase:
    """Temel HRP algoritması: kümeleme, yarı-köşegenleştirme, özyinelemeli ikiye bölme.

    Bu sınıf, üç algoritmik adımı bağımsız metodlar olarak sağlayan bir
    *karışımdır*. MRO çakışmaları olmadan somut model sınıflarının çoklu
    kalıtım yoluyla soyut tabanla birleştirilebilmesi için ``BaseModel``'den
    **miras almaz**.

    Yapıcı Parametreler
    -------------------
    distance_func : callable, optional
        ``f(returns: pd.DataFrame) -> np.ndarray`` — scipy formatında
        *yoğun* bir uzaklık matrisi döndürür. Varsayılan:
        :func:`src.distance.correlation_distance`.
    cov_func : callable, optional
        ``f(returns: pd.DataFrame) -> np.ndarray`` — yıllık kovaryans
        matrisi döndürür. Varsayılan: :func:`src.covariance.sample_covariance`.
    linkage_method : str, optional
        :func:`scipy.cluster.hierarchy.linkage`'a iletilen bağlantı kriteri.
        Varsayılan ``"single"``. Ward yöntemi Öklid mesafesi gerektirir;
        ``"single"`` keyfi metrikler için daha güvenlidir.
    """

    def __init__(
        self,
        distance_func: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
        cov_func: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
        linkage_method: str = "single",
    ) -> None:
        """HRPBase'i takılabilir mesafe ve kovaryans fonksiyonlarıyla başlatır.

        Parameters
        ----------
        distance_func:
            Bir returns DataFrame alıp yoğun uzaklık matrisi döndüren fonksiyon.
            None ise correlation_distance kullanılır.
        cov_func:
            Bir returns DataFrame alıp yıllık kovaryans matrisi (np.ndarray)
            döndüren fonksiyon. None ise sample_covariance kullanılır.
        linkage_method:
            scipy hiyerarşik kümeleme için bağlantı yöntemi.
        """
        self.distance_func = distance_func or correlation_distance
        self.cov_func = cov_func or sample_covariance
        self.linkage_method = linkage_method

    # -----------------------------------------------------------------
    # Adım 1: Ağaç Kümeleme
    # -----------------------------------------------------------------

    def _tree_clustering(
        self,
        dist_condensed: np.ndarray,
        method: Optional[str] = None,
    ) -> np.ndarray:
        """Yoğun uzaklık matrisinden hiyerarşik kümeleme ağacı oluşturur.

        Parameters
        ----------
        dist_condensed:
            :func:`scipy.spatial.distance.squareform` veya projenin
            ``src.distance`` modülündeki uzaklık fonksiyonlarının ürettiği,
            ``N*(N-1)/2`` uzunluğunda yoğun uzaklık matrisi.
        method:
            Bağlantı yöntemi (``'single'``, ``'complete'``, ``'average'``,
            ``'ward'``, vb.). None ise ``self.linkage_method`` kullanılır.

        Returns
        -------
        np.ndarray
            :func:`scipy.cluster.hierarchy.linkage`'da belgelendiği gibi
            ``(N-1, 4)`` boyutunda bağlantı matrisi *Z*.
        """
        if method is None:
            method = self.linkage_method
        Z = linkage(dist_condensed, method=method)
        return Z

    # -----------------------------------------------------------------
    # Adım 2: Yarı-Köşegenleştirme (serileme)
    # -----------------------------------------------------------------

    @staticmethod
    def _quasi_diagonalize(link: np.ndarray) -> list[int]:
        """Korelasyonlu varlıkların komşu olması için varlıkları yeniden sıralar.

        Bağlantı matrisinde kodlanmış dendrogramı gezer ve bir *serileme*
        üretir — yeniden sıralanmış kovaryans matrisinin hiyerarşik yapının
        izin verdiği kadar blok-köşegen olmasını sağlayan orijinal varlık
        indekslerinin bir permütasyonu.

        Algoritma, ağacın kökünden (bağlantı matrisinin son birleşimi)
        başlar ve yalnızca orijinal varlık indeksleri kalana dek yaprak
        olmayan düğümleri özyinelemeli olarak açar.

        Parameters
        ----------
        link:
            ``(N-1, 4)`` boyutunda bağlantı matrisi *Z*.

        Returns
        -------
        list[int]
            Yarı-köşegen sıralamayı temsil eden ``[0, N)`` varlık
            indekslerinin permütasyonu.
        """
        # Orijinal öğe sayısı
        num_items = int(link[-1, 3])

        # Kök kümeden başla (bağlantı matrisinin son satırı).
        # sort_ix, yinelemeli olarak yapraklara açtığımız küme ID'lerini tutar.
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])

        while sort_ix.max() >= num_items:
            # Yerinde çocuk düğümleri ekleyebilmek için yeniden indeksle
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)

            # Yaprak olmayan kümeleri bul (id >= num_items)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values.astype(int) - num_items

            # Her yaprak olmayanı sol çocuğuyla değiştir
            sort_ix[i] = link[j, 0]

            # Sağ çocukları komşu konumlara ekle
            df0 = pd.Series(link[j, 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])

        return sort_ix.astype(int).tolist()

    # -----------------------------------------------------------------
    # Adım 3: Özyinelemeli İkiye Bölme
    # -----------------------------------------------------------------

    @staticmethod
    def _get_cluster_var(
        cov: np.ndarray,
        cluster_indices: list[int],
    ) -> float:
        """Bir küme içindeki ters-varyans portföyünün varyansını hesaplar.

        Küme içinde her varlık, kovaryans alt-matrisinin köşegen elemanının
        (marjinal varyans) tersine orantılı şekilde ağırlıklandırılır.
        Küme varyansı şöyle hesaplanır:

        .. math::

            \\sigma_c^2 = \\mathbf{w}^\\top \\Sigma_c \\, \\mathbf{w},
            \\qquad w_i = \\frac{1/\\sigma_{ii}}{\\sum_j 1/\\sigma_{jj}}

        Parameters
        ----------
        cov:
            Tam kovaryans matrisi, boyut ``(N, N)``.
        cluster_indices:
            Bu kümeye ait varlık indeksleri (*tam* matrise göre).

        Returns
        -------
        float
            Küme içi ters-varyans dağılımı altında küme varyansı.
        """
        cov_sub = cov[np.ix_(cluster_indices, cluster_indices)]
        # Epsilon korumalı köşegen varyanslar
        diag_var = np.diag(cov_sub).copy()
        diag_var = np.maximum(diag_var, _EPSILON)
        inv_var = 1.0 / diag_var
        weights = inv_var / inv_var.sum()
        cluster_variance = float(weights @ cov_sub @ weights)
        return cluster_variance

    @staticmethod
    def _recursive_bisection(
        cov: np.ndarray,
        ordered_indices: list[int],
    ) -> np.ndarray:
        """Yukarıdan aşağıya özyinelemeli ikiye bölmeyle ağırlık dağıtır.

        Tüm sıralı varlıklardan ve 1.0 tekil çarpanından başlayarak
        algoritma sürekli olarak:

        1. Mevcut kümeyi sol ve sağ yarıya böler.
        2. Her yarının küme varyansını hesaplar (küme içi ters-varyans
           ağırlıkları kullanarak).
        3. Sol yarıya ``alpha = 1 - V_L / (V_L + V_R)`` payı, sağ yarıya
           ``1 - alpha`` payı atar. Bu, *daha az* volatil kümeye *daha fazla*
           ağırlık verir.
        4. Bireysel varlıklara ulaşana kadar özyinelemeli devam eder.

        Parameters
        ----------
        cov:
            Tam yıllık kovaryans matrisi, boyut ``(N, N)``.
        ordered_indices:
            Yarı-köşegen sıradaki varlık indeksleri
            (:meth:`_quasi_diagonalize` çıktısı).

        Returns
        -------
        np.ndarray
            *Orijinal* varlık sırasında ``N`` uzunluklu ağırlık vektörü.
        """
        n_assets = cov.shape[0]
        weights = np.ones(n_assets)

        # İş kuyruğu: her giriş henüz bölünmesi gereken varlık indeksleri
        # listesidir (yarı-köşegen sırada).
        clusters = [ordered_indices]

        while clusters:
            next_clusters = []
            for cluster in clusters:
                if len(cluster) == 1:
                    # Yaprak -- bölünecek bir şey yok
                    continue

                # Sol ve sağ yarıya böl
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                # Küme varyansları
                var_left = HRPBase._get_cluster_var(cov, left)
                var_right = HRPBase._get_cluster_var(cov, right)

                # Dağıtım faktörü: düşük varyansli kümeye daha fazla ağırlık
                total_var = var_left + var_right
                if total_var < _EPSILON:
                    # Dejenere durum: eşit böl
                    alpha = 0.5
                else:
                    alpha = 1.0 - var_left / total_var

                # Ağırlık çarpanlarını ölçekle
                weights[left] *= alpha
                weights[right] *= (1.0 - alpha)

                # Daha fazla bölme için çocukları kuyruğa ekle
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)

            clusters = next_clusters

        return weights

    # -----------------------------------------------------------------
    # Tam pipeline (alt sınıf get_weights tarafından çağrılır)
    # -----------------------------------------------------------------

    def _compute_hrp_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Tam HRP pipeline'ını çalıştırır ve portföy ağırlıklarını döndürür.

        Üç adımı yönetir:
        1. ``self.cov_func`` ile kovaryans tahmini.
        2. ``self.distance_func`` ile uzaklık hesabı.
        3. Hiyerarşik kümeleme.
        4. Yarı-köşegenleştirme.
        5. Özyinelemeli ikiye bölme.

        Parameters
        ----------
        returns:
            Basit günlük getiriler DataFrame'i, boyut ``(T, N)``.
            Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Negatif
            olmayan ve toplamı 1.0'a eşit değerlerden oluşur.
        """
        n_assets = len(returns.columns)
        tickers = returns.columns.tolist()

        # Adım 0: Kovaryans ve uzaklık matrislerini hesapla
        cov_matrix = self.cov_func(returns)
        # Bazı cov_func'lar (örn. ledoit_wolf_covariance) bir demet
        # (cov, shrinkage_intensity) döndürür. Her iki durumu da ele al.
        if isinstance(cov_matrix, tuple):
            cov_matrix = cov_matrix[0]

        dist_condensed = self.distance_func(returns)

        logger.debug(
            "HRP pipeline: %d varlık, cov boyutu %s, uzaklık uzunluğu %d",
            n_assets,
            cov_matrix.shape,
            len(dist_condensed),
        )

        # Adım 1: Ağaç kümeleme
        Z = self._tree_clustering(dist_condensed)

        # Adım 2: Yarı-köşegenleştirme
        ordered_indices = self._quasi_diagonalize(Z)

        logger.debug("Yarı-köşegen sıra: %s", ordered_indices)

        # Adım 3: Özyinelemeli ikiye bölme
        raw_weights = self._recursive_bisection(cov_matrix, ordered_indices)

        # Son işlem: küçük negatifleri kırp, yeniden normalleştir
        raw_weights = np.maximum(raw_weights, 0.0)
        weight_sum = raw_weights.sum()
        if weight_sum < _EPSILON:
            # Felaket bir hata oluşursa eşit ağırlığa geri dön
            logger.warning("HRP ağırlıkları ~0'a toplandı; eşit ağırlığa geri dönülüyor.")
            raw_weights = np.full(n_assets, 1.0 / n_assets)
        else:
            raw_weights = raw_weights / weight_sum

        weights = pd.Series(raw_weights, index=tickers)
        return weights


# =============================================================================
# HRP -- somut model (örnek cov + korelasyon mesafeli standart HRP)
# =============================================================================


class HRP(BaseModel, HRPBase):
    """Standart Hiyerarşik Risk Paritesi modeli.

    Örnek kovaryans (yıllıklandırılmış) ve korelasyon tabanlı mesafe kullanır.
    Bu, Lopez de Prado (2016)'dan temel HRP uygulamasıdır.

    Algoritma, matris tersini tamamen önler ve beklenen getiri tahmini
    gerektirmez; bu durum onu Markowitz tipi optimizörlere kıyasla sayısal
    olarak kararlı ve tahmin hatasına dirençli kılar.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """Standart HRP modelini başlatır.

        Parameters
        ----------
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        BaseModel.__init__(self, name="HRP")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """HRP portföy ağırlıklarını hesaplar.

        Parameters
        ----------
        returns:
            Geriye bakış penceresini kapsayan basit günlük getiriler DataFrame'i.
            Boyut ``(T, N)``; *T >= 2* ve *N >= 1*.
            Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Tamamı
            negatif olmayan ve toplamı 1.0'a eşit değerlerden oluşur.

        Raises
        ------
        ValueError
            Returns DataFrame'inin sütunu yoksa veya 2'den az satırı varsa.
        """
        n_assets = len(returns.columns)
        if n_assets == 0:
            raise ValueError("Returns DataFrame'inin sütunu yok (varlık yok).")
        if len(returns) < 2:
            raise ValueError(
                "Kovaryans tahmini için en az 2 getiri gözlemi gerekli, "
                f"mevcut: {len(returns)}."
            )

        # Tek varlık: önemsiz dağıtım
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        weights = self._compute_hrp_weights(returns)

        # Özet logu
        logger.info(
            "HRP portföyü -- sıfırdan büyük ağırlık: %d / %d, "
            "ağırlık aralığı: [%.6f, %.6f]",
            int((weights > 1e-6).sum()),
            n_assets,
            weights.min(),
            weights.max(),
        )

        return weights
