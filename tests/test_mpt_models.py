"""MinVariance ve MaxSharpe portföy modelleri için doğrulama testleri.

Sentetik veriler üzerinde testler: 252 gün x 15 varlık.
Doğrular:
  1. Ağırlıklar 1.0'a toplar
  2. Tüm ağırlıklar negatif değil
  3. MinVariance portföyü eşit ağırlıklıdan düşük varyansa sahip
  4. MaxSharpe portföyü eşit ağırlıklıdan yüksek Sharpe oranına sahip
  5. Kenar durum: tüm beklenen getiriler negatif olduğunda MaxSharpe MinVariance'a geri döner
"""

import numpy as np
import pandas as pd

from src.covariance import sample_covariance
from src.models.min_variance import MinVariance
from src.models.max_sharpe import MaxSharpe
from src.models.ew import EqualWeight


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


def test_min_variance():
    """MinVariance modelini sentetik veriler üzerinde test eder."""
    print("=" * 60)
    print("TEST: MinVariance")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MinVariance()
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

    # 3. Eşit ağırlıklıdan düşük varyans
    cov = sample_covariance(returns)
    w_mv = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    var_mv = float(w_mv @ cov @ w_mv)
    var_ew = float(w_ew @ cov @ w_ew)
    assert var_mv <= var_ew + 1e-10, (
        f"MinVar varyansı ({var_mv:.6f}) > EW varyansı ({var_ew:.6f})"
    )
    print(f"  [PASS] MinVar varyansı ({var_mv:.6f}) <= EW varyansı ({var_ew:.6f})")
    print(f"         Azalma: {(1 - var_mv / var_ew) * 100:.2f}%")

    # Ağırlık dağılımını yazdır
    print(f"  Sıfırdan büyük ağırlıklar: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Maks ağırlık: {weights.max():.4f}")
    print()


def test_max_sharpe():
    """MaxSharpe modelini sentetik veriler üzerinde test eder."""
    print("=" * 60)
    print("TEST: MaxSharpe")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = MaxSharpe()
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

    # 3. Eşit ağırlıklıdan yüksek Sharpe
    cov = sample_covariance(returns)
    mu = returns.mean().values * 252

    w_sr = weights.values
    w_ew = np.full(len(weights), 1.0 / len(weights))

    ret_sr = float(w_sr @ mu)
    vol_sr = np.sqrt(float(w_sr @ cov @ w_sr))
    sharpe_sr = ret_sr / vol_sr if vol_sr > 0 else 0.0

    ret_ew = float(w_ew @ mu)
    vol_ew = np.sqrt(float(w_ew @ cov @ w_ew))
    sharpe_ew = ret_ew / vol_ew if vol_ew > 0 else 0.0

    assert sharpe_sr >= sharpe_ew - 1e-6, (
        f"MaxSharpe SR ({sharpe_sr:.4f}) < EW SR ({sharpe_ew:.4f})"
    )
    print(f"  [PASS] MaxSharpe SR ({sharpe_sr:.4f}) >= EW SR ({sharpe_ew:.4f})")
    print(f"         İyileştirme: {(sharpe_sr / sharpe_ew - 1) * 100:.2f}%")

    # Ağırlık dağılımını yazdır
    print(f"  Sıfırdan büyük ağırlıklar: {(weights > 1e-6).sum()} / {len(weights)}")
    print(f"  Maks ağırlık: {weights.max():.4f}")
    print()


def test_max_sharpe_negative_returns_fallback():
    """Tüm getiriler negatif olduğunda MaxSharpe'ın MinVariance'a geri döndüğünü test eder."""
    print("=" * 60)
    print("TEST: MaxSharpe negatif getiri geri dönüşü")
    print("=" * 60)

    returns = _make_synthetic_returns()
    # Tüm getirileri negatife kaydır
    returns = returns - returns.mean() - 0.01

    model = MaxSharpe()
    weights = model.get_weights(returns)

    # Yine de geçerli ağırlıklar üretmeli
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"Ağırlıklar 1'e toplamıyor: {weights.sum()}"
    )
    assert (weights >= -1e-10).all(), (
        f"Negatif ağırlıklar bulundu: {weights[weights < 0]}"
    )

    # MinVariance çıktısıyla eşleştiğini doğrula
    mv_weights = MinVariance().get_weights(returns)
    diff = (weights - mv_weights).abs().max()
    assert diff < 1e-8, (
        f"Geri dönüş ağırlıkları MinVariance'dan {diff:.2e} farklı"
    )
    print(f"  [PASS] Geri dönüş MinVariance ile eşleşiyor (maks fark={diff:.2e})")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")

    test_min_variance()
    test_max_sharpe()
    test_max_sharpe_negative_returns_fallback()

    print("=" * 60)
    print("TÜM TESTLER BAŞARILI")
    print("=" * 60)
