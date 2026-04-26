"""XGBoost ile güçlendirilmiş Hiyerarşik Risk Paritesi (XGB_HRP).

XGBoost getiri tahminlerini HRP ağırlık dağıtımıyla birleştirir. Model:

1. Geriye bakış penceresinden kesitsel panel özellikler üretir
   (momentum, volatilite, çarpıklık, basıklık, drawdown, ortalamaya dönüş,
   göreli güç) -- ileri görüş yanlılığını önlemek için tümü geriye dönüktür.
2. 21 günlük ileriye dönük getirileri tahmin etmek üzere genişleyen
   walk-forward bölünmede (yüzde 80 eğitim, yüzde 20 erken durdurma
   doğrulaması) bir XGBRegressor eğitir.
3. Tahminleri (0, 1) aralığında bir sigmoid skoruna dönüştürerek pozitif
   beklentiye sahip varlıklara doğru temel HRP ağırlıklarını eğer.

Herhangi bir nedenle XGBoost eğitimi başarısız olursa model sessizce
düz HRP ağırlıklarına geri döner.

Kaynak
------
Lopez de Prado, M. (2016).  Building Diversified Portfolios that Outperform
    Out-of-Sample.  *Journal of Portfolio Management*, 42(4), 59-69.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import RANDOM_SEED
from src.covariance import ledoit_wolf_covariance
from src.distance import correlation_distance
from src.models.base import BaseModel
from src.models.hrp import HRPBase

logger = logging.getLogger(__name__)

# XGBoost eğitimine girişmeden önce gereken minimum panel satırı sayısı.
# 30 varlık ve ~126 kullanılabilir tarihle bu ~3780 satır verir --
# küçük veriye aşırı uydurma riski olmadan anlamlı bir sinyal öğrenmek için yeterli.
_MIN_PANEL_ROWS = 500

# XGBoost hedefi olarak kullanılan ileriye dönük getiri ufku (işlem günü).
_FORWARD_DAYS = 21


# ============================================================================
# Özellik mühendisliği yardımcıları (modül-özel)
# ============================================================================


def _rolling_max_drawdown(cum_returns: pd.Series, window: int) -> pd.Series:
    """*window* dönem boyunca kayan maksimum drawdown'ı hesaplar.

    Parameters
    ----------
    cum_returns:
        Kümülatif getiri serisi (1 + r).cumprod().
    window:
        İşlem günü cinsinden kayan pencere uzunluğu.

    Returns
    -------
    pd.Series
        Kayan maksimum drawdown (negatif veya sıfır değerler; 0 drawdown yok demektir).
    """
    rolling_max = cum_returns.rolling(window, min_periods=window).max()
    drawdown = cum_returns / rolling_max - 1.0
    return drawdown.rolling(window, min_periods=window).min()


# ============================================================================
# XGBHRPModel
# ============================================================================


class XGBHRPModel(BaseModel, HRPBase):
    """XGBoost ile güçlendirilmiş Hiyerarşik Risk Paritesi.

    XGBoost'u ileriye dönük varlık getirilerini tahmin etmek için kullanır,
    ardından pozitif tahmin edilen beklentiye sahip varlıklara doğru temel
    HRP ağırlıklarını eğer.

    XGBoost bileşeni kasıtlı olarak muhafazakardır: sabit hiperparametreler,
    güçlü regularizasyon ve zamansal doğrulama katmanında erken durdurma.
    Eğitim başarısız olursa model, Ledoit-Wolf kovaryansıyla standart HRP'ye
    zarif biçimde degrade olur.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """XGB-HRP modelini başlatır.

        Parameters
        ----------
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        BaseModel.__init__(self, name="XGB_HRP")
        HRPBase.__init__(
            self,
            distance_func=correlation_distance,
            cov_func=ledoit_wolf_covariance,
            linkage_method=linkage_method,
        )

        # Sabit XGBoost hiperparametreleri -- çalışma süresini yönetilebilir
        # tutmak ve aşırı uydurma riskini azaltmak için her yeniden
        # dengelemede kasıtlı olarak ayarlanmaz.
        self._xgb_params: dict = dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            verbosity=0,
        )

    # ----------------------------------------------------------------
    # Özellik mühendisliği
    # ----------------------------------------------------------------

    def _engineer_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Günlük getirilerden kesitsel özellik paneli oluşturur.

        Çıktıdaki her satır bir (tarih, varlık) gözlemine karşılık gelir.
        *t* satırındaki tüm özellikler yalnızca *t* dahil ve öncesindeki
        verileri kullanır.

        Özellikler
        ----------
        momentum_21   : son 21 günlük kümülatif getiri
        momentum_63   : son 63 günlük kümülatif getiri
        momentum_126  : son 126 günlük kümülatif getiri
        volatility_21 : kayan 21 günlük standart sapma
        volatility_63 : kayan 63 günlük standart sapma
        skewness_63   : kayan 63 günlük çarpıklık
        kurtosis_63   : kayan 63 günlük basıklık
        max_drawdown_63 : son 63 günlük maksimum drawdown
        mean_reversion  : (kümülatif fiyat / 63 günlük HA) - 1
        relative_strength : varlığın 21 günlük getirisi eksi kesitsel ortalama

        Parameters
        ----------
        returns:
            Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

        Returns
        -------
        pd.DataFrame
            Sütunlar = özellik isimleri + ``"ticker"`` + ``"date_idx"``
            (orijinal zaman eksenine tamsayı indeksi) olan panel.
            Herhangi bir NaN özelliği olan satırlar düşürülmüştür.
        """
        tickers = returns.columns.tolist()
        T = len(returns)

        # Varlık başına kümülatif getiri indeksi (1 + r).cumprod()
        cum_ret = (1.0 + returns).cumprod()

        panels: list[pd.DataFrame] = []

        for ticker in tickers:
            r = returns[ticker]
            cr = cum_ret[ticker]

            feat = pd.DataFrame(index=returns.index)

            # Momentum özellikleri -- izleyen pencere boyunca kümülatif getiri
            feat["momentum_21"] = r.rolling(21, min_periods=21).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            feat["momentum_63"] = r.rolling(63, min_periods=63).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            feat["momentum_126"] = r.rolling(126, min_periods=126).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )

            # Volatilite özellikleri
            feat["volatility_21"] = r.rolling(21, min_periods=21).std()
            feat["volatility_63"] = r.rolling(63, min_periods=63).std()

            # Yüksek momentler
            feat["skewness_63"] = r.rolling(63, min_periods=63).skew()
            feat["kurtosis_63"] = r.rolling(63, min_periods=63).kurt()

            # İzleyen 63 günde maksimum drawdown
            feat["max_drawdown_63"] = _rolling_max_drawdown(cr, window=63)

            # Ortalamaya dönüş: fiyatın 63 günlük hareketli ortalamasına oranı
            ma_63 = cr.rolling(63, min_periods=63).mean()
            feat["mean_reversion"] = cr / ma_63 - 1.0

            # Sonraki özellik hesabı için ticker ve tarih indeksi
            feat["ticker"] = ticker
            feat["date_idx"] = np.arange(T)

            panels.append(feat)

        panel = pd.concat(panels, ignore_index=True)

        # Göreli güç: varlığın 21 günlük momentumu eksi aynı tarihteki
        # kesitsel ortalama -- salt kesitsel bir özellik.
        cross_mean = panel.groupby("date_idx")["momentum_21"].transform("mean")
        panel["relative_strength"] = panel["momentum_21"] - cross_mean

        # Herhangi bir özelliği NaN olan satırları düşür (önde ısınma dönemi).
        feature_cols = [
            "momentum_21", "momentum_63", "momentum_126",
            "volatility_21", "volatility_63",
            "skewness_63", "kurtosis_63",
            "max_drawdown_63", "mean_reversion",
            "relative_strength",
        ]
        panel = panel.dropna(subset=feature_cols).reset_index(drop=True)

        return panel

    # ----------------------------------------------------------------
    # Walk-forward XGBoost eğitimi ve tahmini
    # ----------------------------------------------------------------

    def _train_predict(self, returns: pd.DataFrame) -> Optional[pd.Series]:
        """XGBoost'u geriye bakış penceresinde eğitir ve sonraki ay getirilerini tahmin eder.

        Walk-forward prosedürü
        ----------------------
        1. Tam geriye bakış penceresi için özellikler üret.
        2. Her (tarih, varlık) satırı için hedef = 21 günlük ileriye dönük
           getiri ata. Son 21 günde hedef olmayan satırlar yalnızca tahmin
           için ayrılır.
        3. Etiketli satırları böl: ilk yüzde 80 eğitim, son yüzde 20
           erken durdurma doğrulaması.
        4. XGBRegressor'ı uydur; en son tarihi tahmin et.

        Parameters
        ----------
        returns:
            Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

        Returns
        -------
        pd.Series veya None
            Her ticker için tahmin edilen sonraki ay getirisi (ticker ile indekslenmiş).
            Veri yetersizliği, XGBoost hatası vb. nedenlerle eğitim
            gerçekleştirilemezse ``None`` döndürür.
        """
        tickers = returns.columns.tolist()
        T = len(returns)

        # ----- 1. Özellikler -----
        panel = self._engineer_features(returns)
        if len(panel) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP: panel yalnızca %d satır içeriyor (gerekli %d); "
                "saf HRP'ye geri dönülüyor.",
                len(panel), _MIN_PANEL_ROWS,
            )
            return None

        feature_cols = [
            "momentum_21", "momentum_63", "momentum_126",
            "volatility_21", "volatility_63",
            "skewness_63", "kurtosis_63",
            "max_drawdown_63", "mean_reversion",
            "relative_strength",
        ]

        # ----- 2. Hedef: 21 günlük ileriye dönük getiri -----
        # *returns* DataFrame'inden varlık başına ileriye dönük getiriler hesapla,
        # ardından (ticker, date_idx) üzerinden panele eşle.
        fwd_returns: dict[str, pd.Series] = {}
        for ticker in tickers:
            r = returns[ticker]
            # t tarihindeki ileriye dönük 21 günlük kümülatif getiri,
            # t+1'den t+21'e kadar olan getirileri kullanır.
            fwd = r.shift(-_FORWARD_DAYS).rolling(_FORWARD_DAYS).apply(
                lambda x: (1 + x).prod() - 1, raw=True
            )
            # shift(-21) ardından rolling(21), t indeksindeki değeri
            # r[t-20]...r[t]'nin çarpımına bırakır; shift sonrası
            # bu r[t+1]...r[t+21]'in çarpımı olur.
            # Daha basit: doğrudan hesapla.
            fwd_simple = pd.Series(np.nan, index=r.index)
            for t in range(T - _FORWARD_DAYS):
                fwd_simple.iloc[t] = (
                    (1 + r.iloc[t + 1 : t + 1 + _FORWARD_DAYS]).prod() - 1
                )
            fwd_returns[ticker] = fwd_simple

        # Hedefi panele eşle
        target_values = []
        for _, row in panel.iterrows():
            tk = row["ticker"]
            di = int(row["date_idx"])
            target_values.append(fwd_returns[tk].iloc[di])
        panel["target"] = target_values

        # ----- 3. Bölme: etiketli ve tahmin satırları -----
        labelled = panel.dropna(subset=["target"]).copy()
        # "Tahmin" satırları her ticker için en son tarihtir.
        max_date_idx = panel["date_idx"].max()
        pred_rows = panel[panel["date_idx"] == max_date_idx].copy()

        if len(labelled) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP: yalnızca %d etiketli satır (gerekli %d); "
                "saf HRP'ye geri dönülüyor.",
                len(labelled), _MIN_PANEL_ROWS,
            )
            return None

        # Zamansal bölme: ilk yüzde 80 eğitim, son yüzde 20 doğrulama
        labelled = labelled.sort_values("date_idx").reset_index(drop=True)
        split_idx = int(len(labelled) * 0.8)

        X_train = labelled.iloc[:split_idx][feature_cols].values
        y_train = labelled.iloc[:split_idx]["target"].values
        X_val = labelled.iloc[split_idx:][feature_cols].values
        y_val = labelled.iloc[split_idx:]["target"].values

        X_pred = pred_rows[feature_cols].values

        # ----- 4. Eğit ve tahmin et -----
        try:
            model = XGBRegressor(
                **self._xgb_params,
                early_stopping_rounds=20,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            # Özellik önem derecelerini logla
            importances = model.feature_importances_
            fi = sorted(
                zip(feature_cols, importances),
                key=lambda x: x[1],
                reverse=True,
            )
            fi_str = ", ".join(f"{name}={imp:.3f}" for name, imp in fi[:5])
            logger.info("XGB_HRP özellik önem dereceleri (ilk 5): %s", fi_str)

            predictions = model.predict(X_pred)
            pred_series = pd.Series(
                predictions,
                index=pred_rows["ticker"].values,
            )
            return pred_series

        except Exception as exc:
            logger.error(
                "XGB_HRP: XGBoost eğitimi başarısız oldu (%s); "
                "saf HRP'ye geri dönülüyor.",
                exc,
            )
            return None

    # ----------------------------------------------------------------
    # Genel arayüz
    # ----------------------------------------------------------------

    def get_weights(self, returns: pd.DataFrame) -> pd.Series:
        """XGB-HRP portföy ağırlıklarını hesaplar.

        Prosedür
        --------
        1. Temel HRP ağırlıklarını al (Ledoit-Wolf kovaryans, korelasyon mesafesi).
        2. XGBoost'u eğit ve tahmin edilen sonraki ay getirilerini al.
        3. HRP ağırlıklarını eğ: tahminleri (0, 1) aralığında bir sigmoid
           skoruna dönüştür, her HRP ağırlığını skoruyla çarp, yeniden normalleştir.
        4. XGBoost başarısız olursa saf HRP ağırlıklarını döndür.

        Parameters
        ----------
        returns:
            Basit günlük getiriler DataFrame'i, boyut ``(T, N)``; T >= 2 ve N >= 1.
            Sütunlar ticker sembollerdir.

        Returns
        -------
        pd.Series
            Ticker sembolüne göre indekslenmiş portföy ağırlıkları. Negatif
            olmayan ve toplamı 1.0'a eşit değerlerden oluşur.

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

        # Adım 2: XGBoost tahminleri
        preds = self._train_predict(returns)

        if preds is None:
            logger.info(
                "XGB_HRP: saf HRP ağırlıkları kullanılıyor (XGBoost kullanılamıyor)."
            )
            return w_hrp

        # Adım 3: HRP ağırlıklarını sigmoid dönüştürülmüş tahminlerle eğ
        # Tahminleri standart sapmalarına bölerek z-skorlarına çevir, ardından
        # her skorun (0, 1) aralığında olması için lojistik sigmoid uygula.
        pred_std = preds.std()
        if pred_std < 1e-12:
            # Tüm tahminler aynı -- eğim etkisiz
            logger.info(
                "XGB_HRP: tahminlerin varyansı sıfır; "
                "saf HRP ağırlıkları kullanılıyor."
            )
            return w_hrp

        z_scores = preds / pred_std
        scores = 1.0 / (1.0 + np.exp(-z_scores))  # sigmoid

        # Ticker'ları hizala (tahminler farklı sırada olabilir)
        tickers = w_hrp.index
        scores = scores.reindex(tickers)

        w_tilted = w_hrp * scores
        w_sum = w_tilted.sum()

        if w_sum < 1e-12:
            logger.warning(
                "XGB_HRP: eğilmiş ağırlıklar ~0'a toplandı; "
                "saf HRP'ye geri dönülüyor."
            )
            return w_hrp

        w_final = w_tilted / w_sum

        logger.info(
            "XGB_HRP portföyü -- sıfırdan büyük ağırlık: %d / %d, "
            "ağırlık aralığı: [%.6f, %.6f], "
            "maksimum eğim oranı: %.4f",
            int((w_final > 1e-6).sum()),
            n_assets,
            w_final.min(),
            w_final.max(),
            float((w_final / w_hrp).max()),
        )

        return w_final
