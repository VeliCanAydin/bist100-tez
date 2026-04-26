"""HMM rejim tespitli HRP (HRP_REGIME).

Hiyerarşik Risk Paritesi ağırlık dağıtımını, piyasanın *sakin* mi yoksa
*kriz* rejimininde mi olduğunu toplam piyasa getirileri ve kayan volatilite
üzerinden tespit eden Gaussian HMM ile birleştirir.

Strateji
--------
1. Örnek kovaryans ve korelasyon mesafesi kullanarak temel HRP ağırlıklarını hesapla.
2. Eşit ağırlıklı piyasa getiri vekili üzerinde uydurulmuş Gaussian HMM ile
   mevcut piyasa rejimini tahmin et (özellikler: günlük getiri + 21 günlük
   kayan volatilite).
3. HMM *kriz* rejimini (daha yüksek ortalama volatiliteye sahip olan rejimi)
   tespit ederse ağırlıkları, ters-volatilite ayarlaması kullanarak
   düşük volatiliteli varlıklara doğru savunmacı biçimde eğ.
4. HMM *sakin* rejimi tespit ederse temel HRP ağırlıklarını olduğu gibi kullan.
5. HMM uydurması başarısız olursa (yakınsama sorunları, yetersiz veri)
   temel HRP ağırlıklarına zarif biçimde geri dön.

HMM'ler başlangıç koşullarına duyarlıdır. Uydurma prosedürü 5 rastgele
başlangıçla çalışır ve en yüksek log-olasılığa sahip modeli seçer.

Kaynaklar
---------
Hamilton, J. D. (1989).  A New Approach to the Economic Analysis of
    Nonstationary Time Series and the Business Cycle.
    *Econometrica*, 57(2), 357-384.

Lopez de Prado, M. (2016).  Building Diversified Portfolios that
    Outperform Out-of-Sample.  *Journal of Portfolio Management*, 42(4),
    59-69.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from config.settings import RANDOM_SEED
from src.covariance import sample_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)

# Denenenecek rastgele HMM başlangıç sayısı.
_N_HMM_INITS = 5

# HMM'i uydurmak için gereken minimum gözlem sayısı.
# 21 günlük kayan volatilite özelliğiyle ilk 20 gözlem NaN olduğundan,
# anlamlı herhangi bir şey eğitmek için en az ~42 kullanılabilir satır gerekir.
_MIN_OBS_FOR_HMM = 42

# Volatilite ayarlamalarında sıfıra bölünmeyi önlemek için küçük sabit.
_EPSILON = 1e-10


class HRPRegime(BaseModel, HRPBase):
    """HMM rejim-bilinçli ağırlık ayarlamalı HRP.

    Sakin piyasalarda model HRP'nin çeşitlendirme özelliklerine güvenir
    ve temel ağırlıkları doğrudan kullanır. Kriz piyasalarında (HMM tarafından
    daha yüksek ortalama volatiliteye sahip rejim olarak tespit edilen)
    model, ters-volatilite üssü ayarlaması kullanarak yüksek volatiliteli
    varlıklardan uzaklaşır ve daha savunmacı bir dağıtım üretir.

    HMM, bireysel hisselerde değil *toplam* piyasa sinyali üzerinde çalışır.
    Bu, rejim etiketinin tek bir hisseye aşırı uymasını önler.
    """

    def __init__(
        self,
        n_regimes: int = 2,
        linkage_method: str = "single",
    ) -> None:
        """HRP-Regime modelini başlatır.

        Parameters
        ----------
        n_regimes:
            Gaussian HMM'deki gizli durum sayısı. Varsayılan ``2``
            (sakin ve kriz).
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        BaseModel.__init__(self, name="HRP_REGIME")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=sample_covariance,
            linkage_method=linkage_method,
        )
        self.n_regimes = n_regimes
        # Sonraki görselleştirme için tarih bazlı rejim etiketlerini sakla.
        self.regime_labels_: Optional[np.ndarray] = None

    # -----------------------------------------------------------------
    # HMM uydurma
    # -----------------------------------------------------------------

    def _fit_hmm(
        self,
        market_returns: pd.Series,
    ) -> tuple[int, dict, GaussianHMM]:
        """Toplam piyasa sinyali üzerine Gaussian HMM uydurur.

        Özellik matrisi iki sütundan oluşur:
        - Günlük piyasa getirisi (tüm varlıkların eşit ağırlıklı ortalaması).
        - Bu getiri serisinin 21 günlük kayan standart sapması.

        Beş rastgele başlangıç denenir ve eğitim verisi üzerinde en yüksek
        log-olasılığa sahip model korunur.

        Parameters
        ----------
        market_returns:
            Piyasa vekilinin eşit ağırlıklı günlük getirisi.

        Returns
        -------
        current_regime : int
            Son gözlemdeki rejim etiketi (0 veya 1).
        regime_params : dict
            ``{"crisis_regime": int, "means": np.ndarray,
              "vols": np.ndarray}`` — hangi rejim indeksinin kriz durumuna
            karşılık geldiğini açıklar.
        model : GaussianHMM
            Uydurulmuş HMM örneği.

        Raises
        ------
        RuntimeError
            Rastgele başlangıçların hiçbiri yakınsamazsa.
        """
        # --- Özellik matrisi oluştur ---
        rolling_vol = market_returns.rolling(21, min_periods=21).std()
        features = pd.DataFrame({
            "return": market_returns,
            "rolling_vol": rolling_vol,
        }).dropna()

        if len(features) < _MIN_OBS_FOR_HMM:
            raise RuntimeError(
                f"Kayan volatilite hesaplandıktan sonra yalnızca {len(features)} "
                f"gözlem mevcut (gerekli >= {_MIN_OBS_FOR_HMM})."
            )

        X = features.values  # boyut (n_obs, 2)

        # --- Birden fazla rastgele başlangıç dene ---
        best_model: Optional[GaussianHMM] = None
        best_score = -np.inf

        for init_idx in range(_N_HMM_INITS):
            try:
                hmm = GaussianHMM(
                    n_components=self.n_regimes,
                    covariance_type="full",
                    n_iter=200,
                    random_state=RANDOM_SEED + init_idx,
                )
                hmm.fit(X)
                score = hmm.score(X)

                if score > best_score:
                    best_score = score
                    best_model = hmm

            except Exception as exc:
                logger.debug(
                    "HRP_REGIME: HMM başlangıcı %d başarısız oldu: %s", init_idx, exc
                )
                continue

        if best_model is None:
            raise RuntimeError(
                "HRP_REGIME: tüm HMM başlangıçları yakınsamadı."
            )

        logger.debug(
            "HRP_REGIME: en iyi HMM log-olasılığı = %.2f "
            "(%d başlangıçtan)",
            best_score,
            _N_HMM_INITS,
        )

        # --- Durumları çöz ---
        state_sequence = best_model.predict(X)
        self.regime_labels_ = state_sequence
        current_regime = int(state_sequence[-1])

        # --- Kriz rejimini belirle ---
        # Kriz rejimi, ortalama kayan volatilitesi daha yüksek olan rejimdir.
        # İkinci özellik sütunu (indeks 1) kayan volatilitedir.
        regime_mean_vols = np.array([
            best_model.means_[k, 1] for k in range(self.n_regimes)
        ])
        crisis_regime = int(np.argmax(regime_mean_vols))

        regime_params = {
            "crisis_regime": crisis_regime,
            "means": best_model.means_,
            "vols": regime_mean_vols,
        }

        return current_regime, regime_params, best_model

    # -----------------------------------------------------------------
    # Rejim-bilinçli ağırlık ayarlaması
    # -----------------------------------------------------------------

    @staticmethod
    def _adjust_for_regime(
        base_weights: pd.Series,
        returns: pd.DataFrame,
        regime: int,
        regime_params: dict,
    ) -> pd.Series:
        """Tespit edilen piyasa rejimine göre HRP ağırlıklarını ayarlar.

        **Kriz** rejiminde ağırlıklar, karekök ters-volatilite ayarlamasıyla
        düşük volatiliteli varlıklara doğru eğilir:

        .. math::

            \\text{adj}_i = \\left(\\frac{\\tilde{\\sigma}}{\\sigma_i}\\right)^{0.5}

        burada :math:`\\tilde{\\sigma}` medyan varlık volatilitesi ve
        :math:`\\sigma_i` varlık *i*'nin standart sapmasıdır. Bu, en volatil
        varlıkların payını tamamen sıfırlamadan azaltır.

        **Sakin** rejimde temel HRP ağırlıkları değiştirilmeden döndürülür.

        Parameters
        ----------
        base_weights:
            Ticker sembolüne göre indekslenmiş HRP ağırlıkları.
        returns:
            Geriye bakış penceresini kapsayan günlük basit getiriler DataFrame'i.
        regime:
            Mevcut rejim etiketi (tamsayı).
        regime_params:
            Hangi etiketin kriz durumuna karşılık geldiğini gösteren
            ``"crisis_regime"`` anahtarlı sözlük.

        Returns
        -------
        pd.Series
            Ayarlanmış portföy ağırlıkları, negatif olmayan ve toplamı 1.0'a eşit.
        """
        crisis_regime = regime_params["crisis_regime"]

        if regime != crisis_regime:
            # Sakin rejim -- temel ağırlıkları olduğu gibi kullan
            return base_weights

        # Kriz rejimi -- ters-volatilite eğimi uygula
        asset_vols = returns.std()
        median_vol = asset_vols.median()

        # Yakın sıfır bireysel volatilitelere karşı güvenlik
        safe_vols = asset_vols.clip(lower=_EPSILON)

        # Karekök yumuşatmalı ayarlama
        adjustment = (median_vol / safe_vols) ** 0.5
        w_adjusted = base_weights * adjustment

        # Toplamı 1'e yeniden normalleştir
        w_sum = w_adjusted.sum()
        if w_sum < _EPSILON:
            logger.warning(
                "HRP_REGIME: ayarlanmış ağırlıklar ~0'a toplandı; "
                "temel HRP ağırlıklarına geri dönülüyor."
            )
            return base_weights

        w_adjusted = w_adjusted / w_sum
        return w_adjusted

    # -----------------------------------------------------------------
    # Genel arayüz
    # -----------------------------------------------------------------

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """Rejim-bilinçli HRP portföy ağırlıklarını hesaplar.

        Prosedür
        --------
        1. Geriye bakış penceresinden temel HRP ağırlıklarını hesapla.
        2. Piyasa getiri vekilini oluştur (tüm varlıkların eşit ağırlıklı
           kesitsel ortalaması).
        3. Mevcut piyasa rejimini tespit etmek için Gaussian HMM uydur.
        4. Kriz rejimi tespit edilirse ağırlıkları düşük volatiliteli varlıklara
           doğru savunmacı biçimde ayarla.
        5. Sakin rejim tespit edilirse temel HRP ağırlıklarını değiştirmeden kullan.
        6. HMM uydurması başarısız olursa temel HRP ağırlıklarına geri dön
           ve uyarı logla.

        Parameters
        ----------
        returns:
            Basit günlük getiriler DataFrame'i, boyut ``(T, N)``; T >= 2 ve N >= 1.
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
                f"En az 2 getiri gözlemi gerekli, mevcut: {len(returns)}."
            )
        if n_assets == 1:
            return pd.Series([1.0], index=returns.columns)

        # Adım 1: Temel HRP ağırlıkları
        w_hrp = self._compute_hrp_weights(returns)

        # Adım 2: Piyasa getiri vekili (eşit ağırlıklı ortalama)
        market_returns = returns.mean(axis=1)

        # Adım 3: HMM uydur ve rejimi tespit et
        try:
            current_regime, regime_params, hmm_model = self._fit_hmm(
                market_returns
            )
        except Exception as exc:
            logger.warning(
                "HRP_REGIME: HMM uydurması başarısız oldu (%s); "
                "temel HRP ağırlıkları kullanılıyor.",
                exc,
            )
            return w_hrp

        # Rejim bilgisini logla
        crisis_regime = regime_params["crisis_regime"]
        regime_label = "KRİZ" if current_regime == crisis_regime else "SAKİN"
        logger.info(
            "HRP_REGIME: %s rejimi tespit edildi (durum=%d, kriz_durumu=%d)",
            regime_label,
            current_regime,
            crisis_regime,
        )

        # Rejim volatilite özelliklerini logla
        for k in range(self.n_regimes):
            label = "kriz" if k == crisis_regime else "sakin"
            logger.info(
                "HRP_REGIME: rejim %d (%s) -- ortalama_getiri=%.6f, "
                "ortalama_kayan_vol=%.6f",
                k,
                label,
                regime_params["means"][k, 0],
                regime_params["means"][k, 1],
            )

        # Geçiş olasılıklarını logla
        try:
            transmat = hmm_model.transmat_
            logger.info(
                "HRP_REGIME: geçiş matrisi:\n%s",
                np.array2string(transmat, precision=4, suppress_small=True),
            )
        except AttributeError:
            pass

        # Adım 4/5: Rejime göre ağırlıkları ayarla
        w_final = self._adjust_for_regime(
            w_hrp, returns, current_regime, regime_params
        )

        logger.info(
            "HRP_REGIME portföyü -- rejim=%s, sıfırdan büyük ağırlık: %d / %d, "
            "ağırlık aralığı: [%.6f, %.6f]",
            regime_label,
            int((w_final > 1e-6).sum()),
            n_assets,
            w_final.min(),
            w_final.max(),
        )

        return w_final
