"""Portföy backtestleri için performans ve risk metrikleri.

Tüm metrikler sıfırdan hesaplanır — quantstats veya empyrical kullanılmaz.
Getiriler TRY cinsinden basit (aritmetik) günlük getiriler olduğu varsayılır.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from config.settings import RISK_FREE_RATE

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


# =============================================================================
# Temel metrik fonksiyonları
# =============================================================================


def total_return(daily_returns: pd.Series) -> float:
    """Tüm dönem boyunca toplam kümülatif getiriyi hesaplar.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Ondalık olarak toplam getiri (örn. %50 için 0.50).
    """
    return float((1.0 + daily_returns).prod() - 1.0)


def cagr(daily_returns: pd.Series) -> float:
    """Bileşik Yıllık Büyüme Oranını hesaplar.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Ondalık olarak CAGR.
    """
    n = len(daily_returns)
    if n == 0:
        return float("nan")
    total = float((1.0 + daily_returns).prod())
    years = n / TRADING_DAYS_PER_YEAR
    if years <= 0 or total <= 0:
        return float("nan")
    return float(total ** (1.0 / years) - 1.0)


# ``annual_return`` cagr için bir takma addır.
annual_return = cagr


def annual_volatility(daily_returns: pd.Series) -> float:
    """Günlük getirilerin yıllıklandırılmış standart sapması.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Ondalık olarak yıllıklandırılmış volatilite.
    """
    if len(daily_returns) < 2:
        return float("nan")
    return float(daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maksimum tepe-çukur düşüşünü hesaplar.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Negatif ondalık olarak maksimum drawdown (örn. -%30 için -0.30).
    """
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.cummax()
    drawdowns = cum / rolling_peak - 1.0
    return float(drawdowns.min())


def max_drawdown_duration_days(daily_returns: pd.Series) -> int:
    """En uzun drawdown süresini işlem günü olarak hesaplar.

    Süre, son öz sermaye zirvesinden toparlanmaya (veya seri sona ererse
    serinin sonuna) kadar ölçülür.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    int
        En uzun drawdown dönemindeki işlem günü sayısı.
    """
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.cummax()
    in_drawdown = cum < rolling_peak

    max_dur = 0
    current_dur = 0
    for flag in in_drawdown:
        if flag:
            current_dur += 1
            max_dur = max(max_dur, current_dur)
        else:
            current_dur = 0
    return int(max_dur)


def calmar_ratio(daily_returns: pd.Series) -> float:
    """Calmar oranını hesaplar (CAGR / |Maksimum Drawdown|).

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Calmar oranı veya maksimum drawdown sıfırsa NaN.
    """
    _cagr = cagr(daily_returns)
    _mdd = max_drawdown(daily_returns)
    if _mdd == 0 or np.isnan(_mdd):
        return float("nan")
    return float(_cagr / abs(_mdd))


def var_95(daily_returns: pd.Series) -> float:
    """Yüzde 95 güven düzeyinde Riske Maruz Değer (tarihi simülasyon).

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Negatif ondalık olarak VaR (örn. günlük -%2 için -0.02).
    """
    if len(daily_returns) == 0:
        return float("nan")
    return float(np.percentile(daily_returns, 5))


def cvar_95(daily_returns: pd.Series) -> float:
    """Yüzde 95 güvende Koşullu Riske Maruz Değer (Beklenen Kısa Düşüş).

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.

    Returns
    -------
    float
        Negatif ondalık olarak CVaR.
    """
    if len(daily_returns) == 0:
        return float("nan")
    cutoff = var_95(daily_returns)
    tail = daily_returns[daily_returns <= cutoff]
    if len(tail) == 0:
        return cutoff
    return float(tail.mean())


def downside_deviation(
    daily_returns: pd.Series,
    target: float = 0.0,
) -> float:
    """``target`` altındaki yıllıklandırılmış aşağı yönlü sapma.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.
    target:
        Minimum kabul edilebilir getiri (varsayılan 0.0).

    Returns
    -------
    float
        Yıllıklandırılmış aşağı yönlü sapma.
    """
    excess = daily_returns - target
    negative_excess = excess[excess < 0]
    if len(negative_excess) == 0:
        return 0.0
    return float(np.sqrt((negative_excess ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """Yıllıklandırılmış Sharpe oranı.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.
    risk_free_rate:
        Yıllıklandırılmış risksiz faiz oranı (ayarlardan varsayılan).

    Returns
    -------
    float
        Sharpe oranı veya volatilite sıfırsa NaN.
    """
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = daily_returns - rf_daily
    vol = excess.std(ddof=1)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    return float(excess.mean() / vol * np.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """Yıllıklandırılmış Sortino oranı.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.
    risk_free_rate:
        Yıllıklandırılmış risksiz faiz oranı.

    Returns
    -------
    float
        Sortino oranı veya aşağı yönlü sapma sıfırsa NaN.
    """
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    ann_excess = (daily_returns.mean() - rf_daily) * TRADING_DAYS_PER_YEAR
    dd = downside_deviation(daily_returns, target=rf_daily)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(ann_excess / dd)


def information_ratio(
    daily_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Kıyaslamaya göre yıllıklandırılmış Bilgi Oranı.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.
    benchmark_returns:
        Basit günlük kıyaslama getirileri serisi. İndeks ile hizalanacaktır.

    Returns
    -------
    float
        Bilgi oranı veya takip hatası sıfırsa NaN.
    """
    aligned_port, aligned_bench = daily_returns.align(benchmark_returns, join="inner")
    active = aligned_port - aligned_bench
    te = active.std(ddof=1)
    if te == 0 or np.isnan(te):
        return float("nan")
    return float(active.mean() / te * np.sqrt(TRADING_DAYS_PER_YEAR))


def avg_turnover(turnover_history: pd.Series) -> float:
    """Yeniden dengeleme başına ortalama tek yönlü devir hızı.

    Parameters
    ----------
    turnover_history:
        Devir hızı değerleri serisi (yeniden dengeleme tarihi başına bir değer).

    Returns
    -------
    float
        Ondalık olarak ortalama tek yönlü devir hızı.
    """
    if len(turnover_history) == 0:
        return float("nan")
    return float(turnover_history.mean())


def effective_n(weights: pd.Series) -> float:
    """Etkili bağımsız bahis sayısı (1 / HHI).

    Parameters
    ----------
    weights:
        Portföy ağırlıkları (toplamı 1.0 olmalıdır).

    Returns
    -------
    float
        Etkili N. 1'den (tam yoğunlaşma) N'e (eşit ağırlık) kadar değişir.
    """
    w = weights.dropna()
    w = w[w > 0]
    hhi = float((w ** 2).sum())
    if hhi == 0:
        return float("nan")
    return float(1.0 / hhi)


# =============================================================================
# Kayan metrikler
# =============================================================================


def compute_rolling_metrics(
    daily_returns: pd.Series,
    window: int = 252,
) -> pd.DataFrame:
    """Kayan Sharpe oranı, volatilite ve drawdown hesaplar.

    Parameters
    ----------
    daily_returns:
        Basit günlük portföy getirileri serisi.
    window:
        İşlem günü cinsinden kayan pencere (varsayılan 252 = 1 yıl).

    Returns
    -------
    pd.DataFrame
        Sütunlar: ``rolling_sharpe``, ``rolling_vol``, ``rolling_drawdown``.
        İndeks ``daily_returns.index`` ile eşleşir. İlk ``window-1`` satır NaN'dır.
    """
    rf_daily = (1.0 + RISK_FREE_RATE) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    rolling_mean = daily_returns.rolling(window).mean()
    rolling_std = daily_returns.rolling(window).std(ddof=1)

    # Kayan Sharpe
    with np.errstate(invalid="ignore", divide="ignore"):
        rolling_sharpe = (
            (rolling_mean - rf_daily) / rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    # Kayan volatilite (yıllıklandırılmış)
    rolling_vol = rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Kayan maksimum drawdown
    cum = (1.0 + daily_returns).cumprod()
    rolling_peak = cum.rolling(window, min_periods=1).max()
    rolling_dd = cum / rolling_peak - 1.0

    return pd.DataFrame(
        {
            "rolling_sharpe": rolling_sharpe,
            "rolling_vol": rolling_vol,
            "rolling_drawdown": rolling_dd,
        },
        index=daily_returns.index,
    )


# =============================================================================
# Özet tablo
# =============================================================================


def compute_metrics(
    backtest_result: dict,
    benchmark_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Bir backtest sonuç sözlüğünden tam metrik kümesini hesaplar.

    Parameters
    ----------
    backtest_result:
        :func:`~src.backtester.run_backtest`'ten gelen çıktı sözlüğü.
    benchmark_returns:
        Bilgi oranı için isteğe bağlı kıyaslama günlük getirileri.

    Returns
    -------
    dict[str, float]
        Metrik adından değere eşleme.
    """
    dr = backtest_result["daily_returns"]
    to = backtest_result["turnover_history"]
    wh = backtest_result["weights_history"]

    # Yeniden dengelemeler boyunca ortalama etkili N
    avg_eff_n = float(wh.apply(effective_n, axis=1).mean()) if not wh.empty else float("nan")

    metrics: dict[str, float] = {
        "total_return": total_return(dr),
        "cagr": cagr(dr),
        "annual_return": annual_return(dr),
        "annual_volatility": annual_volatility(dr),
        "max_drawdown": max_drawdown(dr),
        "max_drawdown_duration_days": float(max_drawdown_duration_days(dr)),
        "calmar_ratio": calmar_ratio(dr),
        "var_95": var_95(dr),
        "cvar_95": cvar_95(dr),
        "downside_deviation": downside_deviation(dr),
        "sharpe_ratio": sharpe_ratio(dr),
        "sortino_ratio": sortino_ratio(dr),
        "avg_turnover": avg_turnover(to),
        "avg_effective_n": avg_eff_n,
    }

    if benchmark_returns is not None:
        metrics["information_ratio"] = information_ratio(dr, benchmark_returns)

    return metrics


def generate_summary_table(
    results_dict: dict[str, dict],
    benchmark_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Tez tablosuna uygun biçimlendirilmiş özet DataFrame oluşturur.

    Parameters
    ----------
    results_dict:
        Model adından backtest sonuç sözlüğüne eşleme
        (:func:`~src.backtester.run_backtest`'ten).
    benchmark_returns:
        Bilgi oranı için isteğe bağlı kıyaslama günlük getirileri.

    Returns
    -------
    pd.DataFrame
        Satırlar = metrikler, sütunlar = model adları. Sayısal biçimlendirme uygulanmış.
    """
    all_metrics: dict[str, dict[str, float]] = {}
    for model_name, result in results_dict.items():
        all_metrics[model_name] = compute_metrics(result, benchmark_returns)

    df = pd.DataFrame(all_metrics)

    # Okunabilir satır etiketleri
    label_map = {
        "total_return": "Toplam Getiri",
        "cagr": "CAGR",
        "annual_return": "Yıllık Getiri",
        "annual_volatility": "Yıllık Volatilite",
        "max_drawdown": "Maksimum Drawdown",
        "max_drawdown_duration_days": "Maks. DD Süresi (gün)",
        "calmar_ratio": "Calmar Oranı",
        "var_95": "VaR %95",
        "cvar_95": "CVaR %95",
        "downside_deviation": "Aşağı Yönlü Sapma",
        "sharpe_ratio": "Sharpe Oranı",
        "sortino_ratio": "Sortino Oranı",
        "information_ratio": "Bilgi Oranı",
        "avg_turnover": "Ort. Devir Hızı",
        "avg_effective_n": "Ort. Etkili N",
    }
    df.index = [label_map.get(idx, idx) for idx in df.index]
    return df
