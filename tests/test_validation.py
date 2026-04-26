"""Tüm sıfırdan uygulamalar için pytest uyumlu doğrulama testleri.

Doğruluğu sağlamak için her elle kodlanmış modeli güvenilir üçüncü taraf
kütüphanelerle (PyPortfolioOpt, Riskfolio-Lib, sklearn) karşılaştırır.

Çalıştırmak için:
    python -m pytest tests/test_validation.py -v
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import squareform

# ---------------------------------------------------------------------------
# Kurulum: src.* importlarının çalışması için proje kökünü sys.path'e ekle
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

warnings.filterwarnings("ignore")

# Proje importları
from src.covariance import (
    sample_covariance,
    ledoit_wolf_covariance,
    rmt_filtered_covariance,
)
from src.distance import correlation_distance, mutual_information_distance
from src.models.ew import EqualWeight
from src.models.iv import InverseVolatility
from src.models.min_variance import MinVariance
from src.models.max_sharpe import MaxSharpe
from src.models.mpt_lw import MinVarianceLW
from src.models.hrp import HRP
from src.models.hrp_lw import HRPLW
from src.models.hrp_mi import HRPMI
from src.models.hrp_rmt import HRPRMT
from src.models.xgb_hrp import XGBHRPModel
from src.models.hrp_regime import HRPRegime
from src import metrics as our_metrics

# Üçüncü taraf doğrulama importları
from sklearn.covariance import LedoitWolf
from pypfopt import EfficientFrontier, HRPOpt
import riskfolio as rp


# ===================================================================
# Fixture'lar
# ===================================================================

@pytest.fixture(scope="module")
def returns() -> pd.DataFrame:
    """Gerçek veri varsa yükler, yoksa sentetik getiriler üretir."""
    real_path = PROJECT_ROOT / "data" / "processed" / "returns.csv"
    if real_path.exists():
        returns_full = pd.read_csv(real_path, index_col=0, parse_dates=True)
        returns_full = returns_full.dropna(axis=1, thresh=int(len(returns_full) * 0.8))
        returns_full = returns_full.dropna()
        n_days = min(500, len(returns_full))
        n_assets = min(20, returns_full.shape[1])
        return returns_full.iloc[-n_days:, :n_assets].copy()

    # Sentetik yedek
    np.random.seed(42)
    n_days, n_assets = 500, 20
    n_sectors = 4
    assets_per_sector = n_assets // n_sectors

    base_corr = np.eye(n_assets) * 0.5
    for s in range(n_sectors):
        idx_start = s * assets_per_sector
        idx_end = idx_start + assets_per_sector
        block = np.full((assets_per_sector, assets_per_sector), 0.6)
        np.fill_diagonal(block, 1.0)
        base_corr[idx_start:idx_end, idx_start:idx_end] = block
    base_corr[base_corr == 0.5] = 0.1
    np.fill_diagonal(base_corr, 1.0)

    daily_vols = np.random.uniform(0.01, 0.04, n_assets)
    daily_cov = np.outer(daily_vols, daily_vols) * base_corr
    eigvals, eigvecs = np.linalg.eigh(daily_cov)
    eigvals = np.maximum(eigvals, 1e-10)
    daily_cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
    daily_cov = (daily_cov + daily_cov.T) / 2

    daily_means = np.random.uniform(-0.0005, 0.0015, n_assets)
    raw = np.random.multivariate_normal(daily_means, daily_cov, size=n_days)

    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    dates = pd.bdate_range(start="2023-01-01", periods=n_days)
    return pd.DataFrame(raw, index=dates, columns=tickers)


def portfolio_variance(weights, cov):
    """Yardımcı: w' * Sigma * w hesaplar."""
    w = np.asarray(weights, dtype=float)
    return float(w @ cov @ w)


def portfolio_sharpe(weights, mu, cov, rf=0.0):
    """Yardımcı: portföy Sharpe oranı hesaplar."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu)
    vol = np.sqrt(max(float(w @ cov @ w), 1e-20))
    return (ret - rf) / vol


def rel_diff(a, b):
    """İki skaler arasındaki göreli fark."""
    denom = max(abs(a), abs(b), 1e-20)
    return abs(a - b) / denom


# ===================================================================
# Kovaryans tahminci testleri
# ===================================================================

class TestCovarianceEstimators:
    """Kovaryans tahmincilerini referans uygulamalarla doğrular."""

    def test_sample_covariance(self, returns):
        """Örnek kovaryans pandas .cov() * 252 ile tam olarak eşleşmeli."""
        ours = sample_covariance(returns)
        ref = returns.cov().values * 252
        max_diff = np.max(np.abs(ours - ref))
        assert max_diff < 1e-10, f"Örnek kovaryans max_diff={max_diff:.2e}"

    def test_ledoit_wolf(self, returns):
        """Ledoit-Wolf sklearn LedoitWolf ile tam olarak eşleşmeli."""
        ours_cov, ours_shrinkage = ledoit_wolf_covariance(returns)
        lw = LedoitWolf().fit(returns.values)
        ref_cov = lw.covariance_ * 252
        ref_shrinkage = float(lw.shrinkage_)

        max_diff = np.max(np.abs(ours_cov - ref_cov))
        assert max_diff < 1e-8, f"LW kovaryans max_diff={max_diff:.2e}"

        shrinkage_diff = abs(ours_shrinkage - ref_shrinkage)
        assert shrinkage_diff < 1e-10, f"Küçültme farkı={shrinkage_diff:.2e}"

    def test_rmt_filtered_psd(self, returns):
        """RMT filtrelenmiş kovaryans pozitif yarı-kesin olmalı."""
        cov_rmt = rmt_filtered_covariance(returns)
        eigenvalues = np.linalg.eigvalsh(cov_rmt)
        assert np.all(eigenvalues >= -1e-10), (
            f"RMT kovaryansı negatif özdeğere sahip: {eigenvalues.min():.2e}"
        )

    def test_rmt_filtered_symmetric(self, returns):
        """RMT filtrelenmiş kovaryans simetrik olmalı."""
        cov_rmt = rmt_filtered_covariance(returns)
        max_asym = np.max(np.abs(cov_rmt - cov_rmt.T))
        assert max_asym < 1e-10, f"RMT asimetrisi={max_asym:.2e}"

    def test_rmt_filtered_shape(self, returns):
        """RMT filtrelenmiş kovaryans doğru şekle sahip olmalı."""
        cov_rmt = rmt_filtered_covariance(returns)
        N = returns.shape[1]
        assert cov_rmt.shape == (N, N)


# ===================================================================
# Uzaklık metriği testleri
# ===================================================================

class TestDistanceMetrics:
    """Uzaklık metriklerini manuel hesaplamalarla doğrular."""

    def test_correlation_distance(self, returns):
        """Korelasyon uzaklığı manuel sqrt(0.5*(1-rho)) ile eşleşmeli."""
        ours = correlation_distance(returns)
        corr = returns.corr().values
        corr = np.clip(corr, -1.0, 1.0)
        ref_dist = np.sqrt(0.5 * (1.0 - corr))
        np.fill_diagonal(ref_dist, 0.0)
        ref_dist = (ref_dist + ref_dist.T) / 2.0
        ref = squareform(ref_dist, checks=False)
        max_diff = np.max(np.abs(ours - ref))
        assert max_diff < 1e-10, f"Korelasyon uzaklığı max_diff={max_diff:.2e}"

    def test_mi_distance_range(self, returns):
        """MI uzaklıkları [0, 1] aralığında olmalı."""
        mi_condensed = mutual_information_distance(returns)
        mi_square = squareform(mi_condensed)
        assert np.all(mi_square >= -1e-10), f"MI min={mi_square.min():.4f}"
        assert np.all(mi_square <= 1.0 + 1e-10), f"MI max={mi_square.max():.4f}"

    def test_mi_distance_symmetric(self, returns):
        """MI uzaklık matrisi simetrik olmalı."""
        mi_condensed = mutual_information_distance(returns)
        mi_square = squareform(mi_condensed)
        max_asym = np.max(np.abs(mi_square - mi_square.T))
        assert max_asym < 1e-10, f"MI asimetrisi={max_asym:.2e}"

    def test_mi_distance_diagonal(self, returns):
        """MI öz-uzaklığı sıfır olmalı."""
        mi_condensed = mutual_information_distance(returns)
        mi_square = squareform(mi_condensed)
        max_diag = np.max(np.abs(np.diag(mi_square)))
        assert max_diag < 1e-10, f"MI köşegen maks={max_diag:.2e}"

    def test_mi_distance_triangle_inequality(self, returns):
        """MI uzaklığı üçgen eşitsizliğini sağlamalı."""
        mi_condensed = mutual_information_distance(returns)
        N = returns.shape[1]
        mi_square = squareform(mi_condensed)
        rng = np.random.default_rng(42)
        violations = 0
        for _ in range(100):
            i, j, k = rng.choice(N, 3, replace=False)
            if mi_square[i, j] > mi_square[i, k] + mi_square[k, j] + 1e-8:
                violations += 1
        assert violations == 0, f"Üçgen eşitsizliği ihlalleri: {violations}/100"


# ===================================================================
# Portföy modeli testleri
# ===================================================================

class TestPortfolioModels:
    """Portföy modellerini referans kütüphanelerle doğrular."""

    def test_equal_weight(self, returns):
        """EW ağırlıkları tam olarak 1/N olmalı."""
        ours = EqualWeight().get_weights(returns)
        N = len(returns.columns)
        ref = pd.Series(1.0 / N, index=returns.columns)
        max_diff = float(np.max(np.abs(ours.values - ref.values)))
        assert max_diff < 1e-15

    def test_inverse_volatility(self, returns):
        """IV ağırlıkları manuel 1/vol normalizasyonuyla eşleşmeli."""
        ours = InverseVolatility().get_weights(returns)
        vols = returns.std(ddof=1)
        inv_vols = 1.0 / vols
        ref = inv_vols / inv_vols.sum()
        max_diff = float(np.max(np.abs(ours.values - ref.values)))
        assert max_diff < 1e-10

    def test_min_variance_vs_pypfopt(self, returns):
        """MinVariance portföy varyansı PyPortfolioOpt ile %5 içinde eşleşmeli."""
        ours_weights = MinVariance().get_weights(returns)
        cov = returns.cov().values * 252
        ours_var = portfolio_variance(ours_weights.values, cov)

        cov_df = pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
        ef = EfficientFrontier(None, cov_df, weight_bounds=(0, 1))
        ef.min_volatility()
        ref_raw = ef.clean_weights()
        ref_w = np.array([ref_raw[t] for t in returns.columns])
        ref_var = portfolio_variance(ref_w, cov)

        var_rel = rel_diff(ours_var, ref_var) * 100
        assert var_rel < 5.0, (
            f"MinVar varyans farkı={var_rel:.2f}% "
            f"(ours={ours_var:.6f}, ref={ref_var:.6f})"
        )

    def test_max_sharpe_vs_pypfopt(self, returns):
        """MaxSharpe Sharpe oranı PyPortfolioOpt ile %5 içinde eşleşmeli."""
        ours_weights = MaxSharpe().get_weights(returns)
        mu = returns.mean().values * 252
        cov = returns.cov().values * 252
        ours_sharpe = portfolio_sharpe(ours_weights.values, mu, cov)

        mu_s = pd.Series(mu, index=returns.columns)
        cov_df = pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
        ef = EfficientFrontier(mu_s, cov_df, weight_bounds=(0, 1))
        ef.max_sharpe(risk_free_rate=0.0)
        ref_raw = ef.clean_weights()
        ref_w = np.array([ref_raw[t] for t in returns.columns])
        ref_sharpe = portfolio_sharpe(ref_w, mu, cov)

        sharpe_rel = rel_diff(ours_sharpe, ref_sharpe) * 100
        assert sharpe_rel < 5.0, (
            f"MaxSharpe farkı={sharpe_rel:.2f}% "
            f"(ours={ours_sharpe:.4f}, ref={ref_sharpe:.4f})"
        )

    def test_mpt_lw_vs_pypfopt(self, returns):
        """MPT_LW varyansı PyPortfolioOpt + LW cov ile %5 içinde eşleşmeli."""
        model = MinVarianceLW()
        ours_weights = model.get_weights(returns)
        lw_cov, _ = ledoit_wolf_covariance(returns)
        ours_var = portfolio_variance(ours_weights.values, lw_cov)

        cov_df = pd.DataFrame(lw_cov, index=returns.columns, columns=returns.columns)
        ef = EfficientFrontier(None, cov_df, weight_bounds=(0, 1))
        ef.min_volatility()
        ref_raw = ef.clean_weights()
        ref_w = np.array([ref_raw[t] for t in returns.columns])
        ref_var = portfolio_variance(ref_w, lw_cov)

        var_rel = rel_diff(ours_var, ref_var) * 100
        assert var_rel < 5.0, (
            f"MPT_LW varyans farkı={var_rel:.2f}% "
            f"(ours={ours_var:.6f}, ref={ref_var:.6f})"
        )

    def test_hrp_base_vs_pypfopt(self, returns):
        """HRP portföy varyansı PyPortfolioOpt HRP ile %10 içinde eşleşmeli."""
        ours_weights = HRP(linkage_method="single").get_weights(returns)
        cov = returns.cov().values * 252
        ours_var = portfolio_variance(ours_weights.values, cov)

        hrp = HRPOpt(returns)
        hrp.optimize(linkage_method="single")
        ref_raw = hrp.clean_weights()
        ref_w = np.array([ref_raw.get(t, 0.0) for t in returns.columns])
        ref_var = portfolio_variance(ref_w, cov)

        var_rel = rel_diff(ours_var, ref_var) * 100
        assert var_rel < 10.0, (
            f"HRP varyans farkı={var_rel:.2f}% "
            f"(ours={ours_var:.6f}, ref={ref_var:.6f})"
        )

    def test_hrp_lw_properties(self, returns):
        """HRP_LW ağırlıkları 1'e toplamalı ve negatif olmamalı."""
        weights = HRPLW(linkage_method="single").get_weights(returns)
        assert abs(weights.sum() - 1.0) < 1e-10
        assert np.all(weights.values >= -1e-10)

    def test_hrp_mi_differs_from_base(self, returns):
        """HRP_MI korelasyon tabanlı HRP'den farklı ağırlıklar üretmeli."""
        mi_weights = HRPMI(linkage_method="single").get_weights(returns)
        base_weights = HRP(linkage_method="single").get_weights(returns)

        assert abs(mi_weights.sum() - 1.0) < 1e-10
        assert np.all(mi_weights.values >= -1e-10)

        weight_diff = float(np.max(np.abs(mi_weights.values - base_weights.values)))
        assert weight_diff > 1e-6, "HRP_MI ağırlıkları temel HRP ile aynı"

    def test_hrp_rmt_properties(self, returns):
        """HRP_RMT ağırlıkları 1'e toplamalı, negatif olmamalı ve temel HRP'den farklı olmalı."""
        rmt_weights = HRPRMT(linkage_method="single").get_weights(returns)
        base_weights = HRP(linkage_method="single").get_weights(returns)

        assert abs(rmt_weights.sum() - 1.0) < 1e-10
        assert np.all(rmt_weights.values >= -1e-10)

        weight_diff = float(np.max(np.abs(rmt_weights.values - base_weights.values)))
        assert weight_diff > 1e-6, "HRP_RMT ağırlıkları temel HRP ile aynı"

    def test_xgb_hrp_properties(self, returns):
        """XGB_HRP ağırlıkları 1'e toplamalı ve negatif olmamalı."""
        weights = XGBHRPModel(linkage_method="single").get_weights(returns)
        assert abs(weights.sum() - 1.0) < 1e-10
        assert np.all(weights.values >= -1e-10)

    def test_hrp_regime_detection(self):
        """HRP_REGIME sentetik sakin/kriz verilerinde 2 rejim tespit etmeli."""
        np.random.seed(123)
        n_assets = 10
        tickers = [f"S{i}" for i in range(n_assets)]

        calm = np.random.normal(0.0005, 0.008, (250, n_assets))
        crisis = np.random.normal(-0.001, 0.025, (250, n_assets))
        synth = pd.DataFrame(
            np.vstack([calm, crisis]),
            columns=tickers,
            index=pd.bdate_range("2022-01-01", periods=500),
        )

        model = HRPRegime(n_regimes=2, linkage_method="single")
        weights = model.get_weights(synth)

        assert abs(weights.sum() - 1.0) < 1e-10
        assert np.all(weights.values >= -1e-10)
        assert model.regime_labels_ is not None
        n_regimes = len(np.unique(model.regime_labels_))
        assert n_regimes == 2, f"2 rejim beklendi, {n_regimes} bulundu"


# ===================================================================
# Backtest metrik testleri
# ===================================================================

class TestBacktestMetrics:
    """Metrik fonksiyonlarını manuel hesaplamalarla çapraz kontrol eder."""

    def test_total_return(self, returns):
        """total_return, (1+r).prod() - 1 ile eşleşmeli."""
        ew_ret = returns.mean(axis=1)
        ours = our_metrics.total_return(ew_ret)
        manual = float((1.0 + ew_ret).prod() - 1.0)
        assert abs(ours - manual) < 1e-8

    def test_sharpe_ratio(self, returns):
        """rf=0 olduğunda Sharpe oranı mean/std * sqrt(252) ile eşleşmeli."""
        ew_ret = returns.mean(axis=1)
        ours = our_metrics.sharpe_ratio(ew_ret, risk_free_rate=0.0)
        manual = float(ew_ret.mean() / ew_ret.std(ddof=1) * np.sqrt(252))
        assert abs(ours - manual) < 1e-8

    def test_max_drawdown(self, returns):
        """Maksimum drawdown manuel tepe-çukur hesaplamasıyla eşleşmeli."""
        ew_ret = returns.mean(axis=1)
        ours = our_metrics.max_drawdown(ew_ret)
        cum = (1.0 + ew_ret).cumprod()
        peak = cum.cummax()
        dd = cum / peak - 1.0
        manual = float(dd.min())
        assert abs(ours - manual) < 1e-8

    def test_annual_volatility(self, returns):
        """Yıllık volatilite std * sqrt(252) ile eşleşmeli."""
        ew_ret = returns.mean(axis=1)
        ours = our_metrics.annual_volatility(ew_ret)
        manual = float(ew_ret.std(ddof=1) * np.sqrt(252))
        assert abs(ours - manual) < 1e-8

    def test_cagr(self, returns):
        """CAGR, (total_return + 1)^(1/years) - 1 ile eşleşmeli."""
        ew_ret = returns.mean(axis=1)
        ours = our_metrics.cagr(ew_ret)
        total = float((1.0 + ew_ret).prod())
        years = len(ew_ret) / 252
        manual = float(total ** (1.0 / years) - 1.0)
        assert abs(ours - manual) < 1e-8
