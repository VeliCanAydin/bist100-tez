"""HRP varyant modelleri için doğrulama testleri: HRP_MI, HRP_LW, HRP_RMT.

Sentetik veriler üzerinde testler: 252 gün x 15 varlık.
Her varyant için doğrular:
  1. Ağırlıklar 1.0'a toplar
  2. Tüm ağırlıklar negatif değil (yalnızca uzun pozisyon)
  3. Ağırlıklar temel HRP'den farklı (varyant gerçekten bir şey yapıyor)
  4. Dört modelin tamamı birbirinden farklı ağırlık vektörleri üretiyor
"""

import logging

import numpy as np
import pandas as pd

from src.models.hrp import HRP
from src.models.hrp_mi import HRPMI
from src.models.hrp_lw import HRPLW
from src.models.hrp_rmt import HRPRMT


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

    # Pozitif ortalama getiriler (yıllık %5-20)
    mu_daily = rng.uniform(0.05, 0.20, n_assets) / 252

    returns = rng.multivariate_normal(mu_daily, cov_daily, size=n_days)
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(returns, columns=tickers)


def _validate_weights(weights: pd.Series, model_name: str) -> None:
    """Ağırlıkların yalnızca uzun pozisyon kısıtlarını karşıladığını doğrular."""
    # 1'e topla
    assert abs(weights.sum() - 1.0) < 1e-8, (
        f"{model_name}: ağırlıklar {weights.sum()}'e topladı, beklenen 1.0"
    )
    print(f"  [PASS] {model_name} ağırlıkları {weights.sum():.10f}'e topladı")

    # Negatif olmayan
    assert (weights >= -1e-10).all(), (
        f"{model_name}: negatif ağırlıklar bulundu: {weights[weights < 0]}"
    )
    print(f"  [PASS] {model_name} tüm ağırlıklar negatif değil (min={weights.min():.2e})")

    # Bilgilendirici özet
    print(
        f"         Sıfırdan büyük: {(weights > 1e-6).sum()} / {len(weights)}, "
        f"maks={weights.max():.4f}"
    )


def test_hrp_mi():
    """HRP-MI modelinin geçerli ve farklı ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: HRP_MI (Karşılıklı Bilgi mesafesi)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPMI()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_MI")
    print()
    return weights


def test_hrp_lw():
    """HRP-LW modelinin geçerli ve farklı ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: HRP_LW (Ledoit-Wolf kovaryansı)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPLW()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_LW")
    print()
    return weights


def test_hrp_rmt():
    """HRP-RMT modelinin geçerli ve farklı ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: HRP_RMT (RMT filtrelenmiş kovaryans)")
    print("=" * 60)

    returns = _make_synthetic_returns()
    model = HRPRMT()
    weights = model.get_weights(returns)
    _validate_weights(weights, "HRP_RMT")
    print()
    return weights


def test_all_variants_differ():
    """Dört HRP varyantının tamamının birbirinden farklı ağırlıklar ürettiğini test eder."""
    print("=" * 60)
    print("TEST: Tüm HRP varyantları farklı ağırlıklar üretiyor")
    print("=" * 60)

    returns = _make_synthetic_returns()

    models = {
        "HRP": HRP(),
        "HRP_MI": HRPMI(),
        "HRP_LW": HRPLW(),
        "HRP_RMT": HRPRMT(),
    }

    all_weights = {}
    for name, model in models.items():
        all_weights[name] = model.get_weights(returns)

    # İkili karşılaştırma: tümü farklı olmalı
    names = list(all_weights.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = (all_weights[names[i]] - all_weights[names[j]]).abs().max()
            assert diff > 1e-6, (
                f"{names[i]} ve {names[j]} aynı ağırlıkları üretti "
                f"(maks fark={diff:.2e})"
            )
            print(f"  [PASS] {names[i]} vs {names[j]}: maks fark = {diff:.6f}")

    # Ağırlık karşılaştırma tablosunu yazdır
    print()
    print("  Ağırlık karşılaştırması (HRP ağırlığına göre ilk 5 varlık):")
    df = pd.DataFrame(all_weights)
    top5 = df["HRP"].nlargest(5).index
    print(df.loc[top5].to_string(float_format="%.4f"))
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    test_hrp_mi()
    test_hrp_lw()
    test_hrp_rmt()
    test_all_variants_differ()

    print("=" * 60)
    print("TÜM HRP VARYANT TESTLERİ BAŞARILI")
    print("=" * 60)
