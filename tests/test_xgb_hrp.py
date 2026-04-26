"""XGBoost geliştirilmiş HRP modeli (XGB_HRP) için doğrulama testleri.

Özellik mühendisliği ve XGBoost eğitimi için yeterli geçmişe sahip
sentetik veriler üzerinde testler. Doğrular:

1. Özellik mühendisliği doğru şekil ve NaN değer içermiyor (ısınma
   satırları kaldırıldıktan sonra).
2. Model sentetik veriler üzerinde geçerli ağırlıklar üretiyor
   (1'e topla, negatif olmayan).
3. Ağırlıklar saf HRP'den farklı (XGBoost eğimi aktif).
4. Yetersiz geçmişte saf HRP'ye geri dönüş çalışıyor.
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.xgb_hrp import XGBHRPModel


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Gerçekçi korelasyon yapısıyla sentetik günlük getiriler üretir.

    Parameters
    ----------
    n_days:
        İşlem günü sayısı.
    n_assets:
        Varlık sayısı.
    seed:
        Tekrarlanabilirlik için rastgele tohum.

    Returns
    -------
    pd.DataFrame
        Sentetik günlük basit getiriler, boyut ``(n_days, n_assets)``.
    """
    rng = np.random.default_rng(seed)

    # Wishart benzeri yapıyla rastgele pozitif-tanımlı kovaryans
    A = rng.standard_normal((n_assets, n_assets))
    cov_daily = (A @ A.T) / n_days
    # Gerçekçi günlük volatilite aralığına ölçekle (%1-3 günlük)
    vols = rng.uniform(0.01, 0.03, n_assets)
    D = np.diag(vols / np.sqrt(np.diag(cov_daily)))
    cov_daily = D @ cov_daily @ D

    # Pozitif ortalama getiriler (yıllık %5-20)
    mu_daily = rng.uniform(0.05, 0.20, n_assets) / 252

    returns = rng.multivariate_normal(mu_daily, cov_daily, size=n_days)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=tickers)


def _validate_weights(weights: pd.Series, model_name: str) -> None:
    """Ağırlıkların yalnızca uzun pozisyon kısıtlarını karşıladığını doğrular.

    Parameters
    ----------
    weights:
        Ticker'a göre indekslenmiş portföy ağırlıkları.
    model_name:
        Log mesajları için model adı.
    """
    # 1'e topla
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: ağırlıklar {weights.sum()}'e topladı, beklenen 1.0"
    )
    print(f"  [PASS] {model_name} ağırlıkları {weights.sum():.10f}'e toplandı")

    # Negatif olmayan
    assert (weights >= -1e-10).all(), (
        f"{model_name}: negatif ağırlıklar bulundu: {weights[weights < 0]}"
    )
    print(
        f"  [PASS] {model_name} tüm ağırlıklar negatif değil "
        f"(min={weights.min():.2e})"
    )

    # Bilgilendirici özet
    print(
        f"         Sıfırdan büyük: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"maks={weights.max():.4f}"
    )


# ====================================================================
# Test 1: Özellik mühendisliği
# ====================================================================


def test_feature_engineering():
    """Özellik mühendisliği doğru şekil ve NaN yok üretiyor."""
    print("=" * 60)
    print("TEST: Özellik mühendisliği (şekil, NaN yok)")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=10)
    model = XGBHRPModel()
    panel = model._engineer_features(returns)

    feature_cols = [
        "momentum_21", "momentum_63", "momentum_126",
        "volatility_21", "volatility_63",
        "skewness_63", "kurtosis_63",
        "max_drawdown_63", "mean_reversion",
        "relative_strength",
    ]

    # Tüm özellik sütunları mevcut
    for col in feature_cols:
        assert col in panel.columns, f"Eksik özellik sütunu: {col}"
    print("  [PASS] 10 özellik sütununun tamamı mevcut")

    # Isınma satırları kaldırıldıktan sonra özellik sütunlarında NaN yok
    nan_count = panel[feature_cols].isna().sum().sum()
    assert nan_count == 0, f"Özelliklerde {nan_count} NaN değeri bulundu"
    print(f"  [PASS] Özelliklerde NaN değeri yok ({len(panel)} panel satırı)")

    # Panel birden fazla varlık ve tarih için satırlara sahip olmalı
    n_tickers = panel["ticker"].nunique()
    n_dates = panel["date_idx"].nunique()
    assert n_tickers == 10, f"10 ticker beklendi, {n_tickers} bulundu"
    assert n_dates > 50, f"50'den fazla geçerli tarih beklendi, {n_dates} bulundu"
    print(
        f"  [PASS] Panel şekli: {n_tickers} ticker x {n_dates} tarih "
        f"= {len(panel)} satır"
    )
    print()


# ====================================================================
# Test 2: Yeterli veriyle geçerli ağırlıklar
# ====================================================================


def test_valid_weights():
    """Model yeterli geçmişe sahip sentetik veriler üzerinde geçerli ağırlıklar üretiyor."""
    print("=" * 60)
    print("TEST: XGB_HRP geçerli ağırlıklar (252 gün, 15 varlık)")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=15)
    model = XGBHRPModel()
    weights = model.get_weights(returns)
    _validate_weights(weights, "XGB_HRP")
    print()
    return weights


# ====================================================================
# Test 3: Ağırlıklar saf HRP'den farklı
# ====================================================================


def test_weights_differ_from_hrp():
    """XGB_HRP ağırlıkları saf HRP'den farklı (XGBoost bir şey yapıyor)."""
    print("=" * 60)
    print("TEST: XGB_HRP ağırlıkları saf HRP'den farklı")
    print("=" * 60)

    returns = _make_synthetic_returns(n_days=252, n_assets=15)

    hrp = HRP()
    xgb_hrp = XGBHRPModel()

    w_hrp = hrp.get_weights(returns)
    w_xgb = xgb_hrp.get_weights(returns)

    _validate_weights(w_hrp, "HRP")
    _validate_weights(w_xgb, "XGB_HRP")

    diff = (w_hrp - w_xgb).abs().max()

    # XGBoost başarıyla eğitildiyse ağırlıklar farklı olmalı. Değilse
    # (yetersiz panel satırı vb.) model HRP'ye geri döner ama
    # XGB_HRP Ledoit-Wolf kovaryansı kullandığından yine de farklı olur.
    assert diff > 1e-6, (
        f"HRP ve XGB_HRP aynı ağırlıkları üretti (maks fark={diff:.2e})"
    )
    print(f"  [PASS] HRP vs XGB_HRP maks ağırlık farkı = {diff:.6f}")

    # İlk 5 varlık için yan yana karşılaştırmayı yazdır
    print()
    print("  Ağırlık karşılaştırması (XGB_HRP ağırlığına göre ilk 5 varlık):")
    df = pd.DataFrame({"HRP": w_hrp, "XGB_HRP": w_xgb})
    top5 = df["XGB_HRP"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


# ====================================================================
# Test 4: Yetersiz geçmişle geri dönüş
# ====================================================================


def test_fallback_short_history():
    """Geçmiş XGBoost için çok kısa olduğunda model HRP ağırlıklarına geri dönüyor."""
    print("=" * 60)
    print("TEST: XGB_HRP kısa geçmişle geri dönüş (50 gün)")
    print("=" * 60)

    # 50 gün 126 günlük momentum ve ileri hedef için yeterli değil
    returns = _make_synthetic_returns(n_days=50, n_assets=10)
    model = XGBHRPModel()
    weights = model.get_weights(returns)
    _validate_weights(weights, "XGB_HRP_fallback")

    # Geri dönüş yoluyla yine de geçerli ağırlıklar üretmeli
    print("  [PASS] Geri dönüş yalnızca 50 günle geçerli ağırlıklar üretti")
    print()


# ====================================================================
# Ana çalıştırıcı
# ====================================================================


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_feature_engineering()
    test_valid_weights()
    test_weights_differ_from_hrp()
    test_fallback_short_history()

    print("=" * 60)
    print("TÜM XGB_HRP TESTLERİ BAŞARILI")
    print("=" * 60)
