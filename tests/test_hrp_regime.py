"""HRP_REGIME modeli (HMM rejim tespiti + HRP) için doğrulama testleri.

Tests
-----
1. Rastgele veriler üzerinde temel ağırlık kısıtları (1'e topla, negatif olmayan).
2. İki farklı volatilite dönemi olan sentetik veride rejim tespiti:
   ilk 126 gün düşük-vol, sonraki 126 gün yüksek-vol. HMM 2 rejim tespit etmeli
   ve bunları farklı etiketlemeli.
3. Kriz ayarlaması temel HRP'den farklı ağırlıklar üretiyor.
4. HMM uydurması için veri çok kısa olduğunda zarif geri dönüş.
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.hrp_regime import HRPRegime


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Gerçekçi korelasyon yapısıyla sentetik günlük getiriler üretir."""
    rng = np.random.default_rng(seed)

    # Wishart benzeri yapıyla rastgele pozitif-tanımlı kovaryans
    A = rng.standard_normal((n_assets, n_assets))
    cov_daily = (A @ A.T) / n_days
    # Gerçekçi günlük volatilite aralığına ölçekle (%1-3 günlük)
    vols = rng.uniform(0.01, 0.03, n_assets)
    D = np.diag(vols / np.sqrt(np.diag(cov_daily)))
    cov_daily = D @ cov_daily @ D

    mu_daily = rng.uniform(0.05, 0.20, n_assets) / 252

    returns = rng.multivariate_normal(mu_daily, cov_daily, size=n_days)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=tickers)


def _make_regime_switching_returns(
    n_days_per_regime: int = 126,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """İki farklı volatilite rejimi olan getiriler üretir.

    İlk yarı: düşük-vol (günlük std ~ %0.5).
    İkinci yarı: yüksek-vol (günlük std ~ %3).
    """
    rng = np.random.default_rng(seed)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]

    # Rejim 1: sakin (düşük volatilite)
    low_vol = 0.005
    returns_calm = rng.normal(
        loc=0.0003,
        scale=low_vol,
        size=(n_days_per_regime, n_assets),
    )

    # Rejim 2: kriz (yüksek volatilite)
    high_vol = 0.03
    returns_crisis = rng.normal(
        loc=-0.001,
        scale=high_vol,
        size=(n_days_per_regime, n_assets),
    )

    returns = np.vstack([returns_calm, returns_crisis])
    return pd.DataFrame(returns, columns=tickers)


def _validate_weights(weights: pd.Series, model_name: str) -> None:
    """Ağırlıkların yalnızca uzun pozisyon kısıtlarını karşıladığını doğrular."""
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: ağırlıklar {weights.sum()}'e topladı, beklenen 1.0"
    )
    print(f"  [PASS] {model_name} ağırlıkları {weights.sum():.10f}'e topladı")

    assert (weights >= -1e-10).all(), (
        f"{model_name}: negatif ağırlıklar bulundu: {weights[weights < 0]}"
    )
    print(
        f"  [PASS] {model_name} tüm ağırlıklar negatif değil "
        f"(min={weights.min():.2e})"
    )

    print(
        f"         Sıfırdan büyük: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"maks={weights.max():.4f}"
    )


def test_basic_weight_constraints():
    """HRP_REGIME rastgele veriler üzerinde geçerli portföy ağırlıkları üretiyor."""
    print("=" * 60)
    print("TEST: HRP_REGIME temel ağırlık kısıtları")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPRegime(n_regimes=2)
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_REGIME")

    # Rejim etiketlerinin saklandığını doğrula
    assert model.regime_labels_ is not None, (
        "HRP_REGIME: get_weights sonrası regime_labels_ dolu olmalı"
    )
    print(
        f"  [PASS] regime_labels_ saklandı "
        f"({len(model.regime_labels_)} gözlem)"
    )
    print()


def test_hmm_detects_two_regimes():
    """HMM iki farklı volatilite rejimini doğru tespit ediyor.

    Orta noktada net yapısal kırılma olan sentetik veri kullanır:
    126 gün düşük-vol, ardından 126 gün yüksek-vol.
    """
    print("=" * 60)
    print("TEST: HMM iki farklı volatilite rejimini tespit ediyor")
    print("=" * 60)

    returns = _make_regime_switching_returns(n_days_per_regime=126)
    model = HRPRegime(n_regimes=2)

    # Piyasa getiri vekilini hesapla
    market_returns = returns.mean(axis=1)

    # HMM uydur
    current_regime, regime_params, hmm_model = model._fit_hmm(market_returns)

    # HMM tam olarak 2 rejim etiketi üretmeli
    unique_regimes = np.unique(model.regime_labels_)
    assert len(unique_regimes) == 2, (
        f"2 benzersiz rejim beklendi, {len(unique_regimes)} bulundu: "
        f"{unique_regimes}"
    )
    print(f"  [PASS] HMM {len(unique_regimes)} rejim tespit etti")

    # Kriz rejiminin ortalama kayan volatilitesi daha yüksek olmalı
    crisis_regime = regime_params["crisis_regime"]
    calm_regime = 1 - crisis_regime
    assert regime_params["vols"][crisis_regime] > regime_params["vols"][calm_regime], (
        "Kriz rejiminin ortalama volatilitesi sakin rejimden yüksek olmalı"
    )
    print(
        f"  [PASS] Kriz rejimi (durum={crisis_regime}) daha yüksek "
        f"ortalama vol'a sahip ({regime_params['vols'][crisis_regime]:.6f}), "
        f"sakin rejimden ({regime_params['vols'][calm_regime]:.6f})"
    )

    # Son gözlemin (yüksek-vol dönemi) kriz olarak sınıflandırıldığını kontrol et.
    # Çok belirgin vol kırılmasıyla bu sağlanmalı.
    assert current_regime == crisis_regime, (
        f"Son gözlemin kriz rejimi olması beklendi "
        f"(durum={crisis_regime}), {current_regime} bulundu"
    )
    print(
        f"  [PASS] Son gözlem KRİZ olarak sınıflandırıldı "
        f"(durum={current_regime})"
    )

    # Rejim etiketlerinin yaklaşık orta noktada geçiş gösterdiğini doğrula
    n_total = len(model.regime_labels_)
    midpoint = n_total // 2
    # İlk yarının büyük çoğunluğu bir rejim, ikinci yarı diğeri olmalı
    first_half_dominant = np.bincount(
        model.regime_labels_[:midpoint]
    ).argmax()
    second_half_dominant = np.bincount(
        model.regime_labels_[midpoint:]
    ).argmax()
    assert first_half_dominant != second_half_dominant, (
        "İlk yarı ve ikinci yarı farklı rejimler tarafından domine edilmeli"
    )
    print(
        f"  [PASS] Orta noktada rejim geçişi tespit edildi "
        f"(ilk_yarı={first_half_dominant}, ikinci_yarı={second_half_dominant})"
    )
    print()


def test_crisis_adjustment_differs_from_base():
    """Kriz rejiminde ayarlanmış ağırlıklar temel HRP'den farklı olmalı."""
    print("=" * 60)
    print("TEST: Kriz rejimi temel HRP'den farklı ağırlıklar üretiyor")
    print("=" * 60)

    # Son gözlemin krizde olması için rejim geçişli veri kullan
    returns = _make_regime_switching_returns(n_days_per_regime=126)
    model = HRPRegime(n_regimes=2)
    w_regime = model.get_weights(returns)

    base_model = HRP()
    w_base = base_model.get_weights(returns)

    _validate_weights(w_regime, "HRP_REGIME")

    max_diff = (w_regime - w_base).abs().max()
    assert max_diff > 1e-6, (
        f"Rejim ağırlıkları temel HRP'den farklı olmalı "
        f"(maks fark={max_diff:.2e})"
    )
    print(f"  [PASS] Rejim vs temel HRP: maks ağırlık farkı = {max_diff:.6f}")

    # Karşılaştırmayı yazdır
    print()
    print("  Ağırlık karşılaştırması (HRP ağırlığına göre ilk 5):")
    df = pd.DataFrame({"HRP_BASE": w_base, "HRP_REGIME": w_regime})
    df["fark"] = (df["HRP_REGIME"] - df["HRP_BASE"]).abs()
    top5 = df["HRP_BASE"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


def test_calm_regime_matches_base():
    """Sakin rejimde ağırlıklar temel HRP ile eşleşmeli (ayarlama yok)."""
    print("=" * 60)
    print("TEST: Sakin rejim temel HRP ağırlıklarını değiştirmeden kullanıyor")
    print("=" * 60)

    # Son gözlemin sakin olduğu veri oluştur:
    # rejim sırasını ters çevir -- önce kriz, sonra sakin
    returns_crisis = _make_regime_switching_returns(
        n_days_per_regime=126
    )
    # Sakin dönem sonda olsun diye ters çevir
    returns_flipped = returns_crisis.iloc[::-1].reset_index(drop=True)

    model = HRPRegime(n_regimes=2)
    w_regime = model.get_weights(returns_flipped)

    base_model = HRP()
    w_base = base_model.get_weights(returns_flipped)

    _validate_weights(w_regime, "HRP_REGIME_CALM")

    # Sakin rejimde model temel ağırlıkları döndürmeli (ayarlama yok)
    max_diff = (w_regime - w_base).abs().max()
    assert max_diff < 1e-10, (
        f"Sakin rejimde ağırlıklar tam olarak temel HRP ile eşleşmeli "
        f"(maks fark={max_diff:.2e})"
    )
    print(
        f"  [PASS] Sakin rejim ağırlıkları temel HRP ile eşleşiyor "
        f"(maks fark={max_diff:.2e})"
    )
    print()


def test_fallback_on_short_data():
    """Model çok kısa verilerle temel HRP'ye zarif biçimde geri dönüyor."""
    print("=" * 60)
    print("TEST: Yetersiz veriyle HMM için zarif geri dönüş")
    print("=" * 60)

    # 30 gözlem -- HRP için yeterli ama HMM için çok az
    # (kayan vol için 21 + minimum 42 gerekli)
    returns = _make_synthetic_returns(n_days=30)
    model = HRPRegime(n_regimes=2)
    weights = model.get_weights(returns)

    _validate_weights(weights, "HRP_REGIME_FALLBACK")

    # Geri dönülmüş olmalı, dolayısıyla regime_labels_ None
    assert model.regime_labels_ is None, (
        "Yetersiz veriyle regime_labels_ None kalmalı "
        "(HMM uydurulamadı)"
    )
    print(
        f"  [PASS] Temel HRP'ye geri dönüldü "
        f"(regime_labels_ beklendiği gibi None)"
    )
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_basic_weight_constraints()
    test_hmm_detects_two_regimes()
    test_crisis_adjustment_differs_from_base()
    test_calm_regime_matches_base()
    test_fallback_on_short_data()

    print("=" * 60)
    print("TÜM HRP_REGIME TESTLERİ BAŞARILI")
    print("=" * 60)
