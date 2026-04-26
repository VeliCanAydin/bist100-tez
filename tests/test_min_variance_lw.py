"""MinVarianceLW portföy modeli için doğrulama testleri.

Sentetik veriler üzerinde testler: 252 gün x 15 varlık.
Doğrular:
  1. Ağırlıklar 1.0'a toplar
  2. Tüm ağırlıklar negatif değil
  3. MinVarianceLW eşit ağırlıklıdan düşük varyansa sahip (LW kovaryans kullanarak)
  4. Küçültme yoğunluğu saklanmış ve geçerli [0, 1] aralığında
  5. MinVarianceLW ağırlıkları MinVariance ağırlıklarından farklı (farklı kovaryans)
  6. Her iki model de aynı veriler üzerinde geçerli portföyler üretiyor
"""

import numpy as np
import pandas as pd

from src.covariance import ledoit_wolf_covariance, sample_covariance
from src.models.mpt_lw import MinVarianceLW
from src.models.min_variance import MinVariance


def _make_synthetic_returns(
    n_days: int = 252,
    n_assets: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Gerçekçi korelasyon yapısıyla sentetik günlük getiriler üretir."""
    rng = np.random.default_rng(seed)

    # Wishart benzeri yapıyla rastgele pozitif-tanımlı korelasyon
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


def test_min_variance_lw_basic():
    """MinVarianceLW modelinin geçerli ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: MinVarianceLW temel kısıtlar")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVarianceLW()
    weights = model.get_weights(returns)

    # 1. Ağırlıklar 1'e toplar
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"Ağırlıklar 1'e toplamıyor: {weights.sum()}"
    )
    print(f"  [PASS] Ağırlıklar {weights.sum():.10f}'e toplandı")

    # 2. Tümü negatif olmayan
    assert (weights >= -1e-10).all(), (
        f"Negatif ağırlıklar bulundu: {weights[weights < 0]}"
    )
    print(f"  [PASS] Tüm ağırlıklar negatif değil (min={weights.min():.2e})")

    # 3. Eşit ağırlıklıdan düşük varyans (LW kovaryans kullanarak)
    cov_lw, _ = ledoit_wolf_covariance(returns)
    w_lw = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    var_lw = float(w_lw @ cov_lw @ w_lw)
    var_ew = float(w_ew @ cov_lw @ w_ew)
    assert var_lw <= var_ew + 1e-10, (
        f"MinVarianceLW varyansı ({var_lw:.6f}) > EW varyansı ({var_ew:.6f})"
    )
    print(f"  [PASS] MinVarianceLW varyansı ({var_lw:.6f}) <= EW varyansı ({var_ew:.6f})")
    print(f"         Azalma: {(1 - var_lw / var_ew) * 100:.2f}%")

    # Ağırlık dağılımını yazdır
    print(f"  Sıfırdan büyük ağırlıklar: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Maks ağırlık: {weights.max():.4f}")
    print()


def test_shrinkage_intensity():
    """Küçültme yoğunluğunun saklandığını ve geçerli olduğunu test eder."""
    print("=" * 60)
    print("TEST: Küçültme yoğunluğu")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVarianceLW()

    # Uydurmadan önce None olmalı
    assert model.last_shrinkage_intensity is None, (
        "get_weights() öncesi küçültme yoğunluğu None olmalı"
    )
    print("  [PASS] Uydurmadan önce küçültme yoğunluğu None")

    weights = model.get_weights(returns)

    # Uydurmadan sonra [0, 1] aralığında olmalı
    alpha = model.last_shrinkage_intensity
    assert alpha is not None, "get_weights() sonrası küçültme yoğunluğu None"
    assert 0.0 <= alpha <= 1.0, (
        f"Küçültme yoğunluğu {alpha} [0, 1] dışında"
    )
    print(f"  [PASS] Küçültme yoğunluğu: {alpha:.6f} ([0, 1] aralığında)")
    print()


def test_lw_vs_sample_covariance_weights():
    """LW ve örnek kovaryansın farklı ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: MinVarianceLW vs MinVariance ağırlık karşılaştırması")
    print("=" * 60)

    returns = _make_synthetic_returns()

    model_lw = MinVarianceLW()
    model_mv = MinVariance()

    weights_lw = model_lw.get_weights(returns)
    weights_mv = model_mv.get_weights(returns)

    # Her ikisi de geçerli olmalı
    assert abs(weights_lw.sum() - 1.0) < 1e-8, "LW ağırlıkları 1'e toplamıyor"
    assert abs(weights_mv.sum() - 1.0) < 1e-8, "MV ağırlıkları 1'e toplamıyor"
    assert (weights_lw >= -1e-10).all(), "LW negatif ağırlıklara sahip"
    assert (weights_mv >= -1e-10).all(), "MV negatif ağırlıklara sahip"
    print("  [PASS] Her iki model de geçerli ağırlıklar üretiyor")

    # Ağırlıklar farklı olmalı (LW küçültme kovaryansı değiştiriyor)
    max_diff = (weights_lw - weights_mv).abs().max()
    mean_diff = (weights_lw - weights_mv).abs().mean()
    print(f"  Maks ağırlık farkı:    {max_diff:.6f}")
    print(f"  Ortalama ağırlık farkı: {mean_diff:.6f}")

    # 15 varlık ve 252 günle küçültme belirgin etkiye sahip olmalı
    assert max_diff > 1e-6, (
        f"Ağırlıklar şüphe verici şekilde aynı (maks fark={max_diff:.2e}). "
        "LW küçültme örnek kovaryansdan farklı ağırlıklar üretmeli."
    )
    print("  [PASS] Ağırlıklar farklı (küçültme etkili)")

    # Her modelin kendi kovaryansı altında portföy volatilitelerini karşılaştır
    cov_sample = sample_covariance(returns)
    cov_lw, shrinkage = ledoit_wolf_covariance(returns)

    vol_mv_sample = np.sqrt(float(weights_mv.values @ cov_sample @ weights_mv.values))
    vol_lw_lw = np.sqrt(float(weights_lw.values @ cov_lw @ weights_lw.values))

    print(f"  MinVar yıllık vol (örnek cov): {vol_mv_sample:.4f}")
    print(f"  MinVarianceLW yıllık vol (LW cov):    {vol_lw_lw:.4f}")
    print(f"  Küçültme yoğunluğu: {shrinkage:.6f}")
    print()


def test_model_name():
    """Model adının doğru ayarlandığını test eder."""
    print("=" * 60)
    print("TEST: Model adı")
    print("=" * 60)

    model = MinVarianceLW()
    assert model.name == "MPT_LW", f"'MPT_LW' beklendi, '{model.name}' alındı"
    print(f"  [PASS] Model adı '{model.name}'")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")

    test_min_variance_lw_basic()
    test_shrinkage_intensity()
    test_lw_vs_sample_covariance_weights()
    test_model_name()

    print("=" * 60)
    print("TÜM TESTLER BAŞARILI")
    print("=" * 60)
