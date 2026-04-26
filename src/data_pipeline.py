"""
BIST100 portföy optimizasyonu için veri pipeline'ı.

Yahoo Finance'tan BIST100 fiyat verilerini indirir, temizler ve işler.
Tüm fiyatlar TRY cinsindendir — USD'ye dönüşüm yapılmaz.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import (
    BACKTEST_END,
    BACKTEST_START,
    BIST100_TICKERS,
    CACHE_DIR,
    DATA_DIR,
    MIN_HISTORY_DAYS,
    TOP_N_STOCKS,
    LOOKBACK_DAYS,
    REBALANCE_FREQ,
)

logger = logging.getLogger(__name__)

RAW_PRICES_PATH = DATA_DIR / "raw" / "bist100_prices.csv"
RAW_VOLUME_PATH = DATA_DIR / "raw" / "bist100_volume.csv"
PROCESSED_PRICES_PATH = DATA_DIR / "processed" / "prices_clean.csv"
PROCESSED_RETURNS_PATH = DATA_DIR / "processed" / "returns.csv"


def download_raw_prices(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Verilen tickerlar için düzeltilmiş kapanış fiyatları ve hacim indirir.

    Verimlilik için yfinance toplu indirme kullanır. İndirilemeyen tickerlar
    (veri yok, listeden çıkarılmış vb.) uyarıyla atlanır.
    Sonuçlar data/raw/ dizinine kaydedilir.

    Parameters
    ----------
    tickers:
        Yahoo Finance ticker sembolleri listesi (örn. ``["GARAN.IS", "THYAO.IS"]``).
    start:
        ``YYYY-MM-DD`` formatında başlangıç tarihi (dahil).
    end:
        ``YYYY-MM-DD`` formatında bitiş tarihi (dahil).

    Returns
    -------
    pd.DataFrame
        Sütunlar ticker, indeks tarih olan düzeltilmiş kapanış fiyatları
        DataFrame'i. Hacim yan etki olarak diske kaydedilir ama döndürülmez.
    """
    logger.info("%d ticker için %s'den %s'e veri indiriliyor", len(tickers), start, end)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("yfinance boş DataFrame döndürdü — ticker listesini ve tarih aralığını kontrol edin.")

    # Birden fazla ticker olduğunda yfinance MultiIndex (alan, ticker) döndürür
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
        volume = raw["Volume"].copy()
    else:
        # Tek ticker kenar durumu
        prices = raw[["Close"]].copy()
        prices.columns = tickers
        volume = raw[["Volume"]].copy()
        volume.columns = tickers

    # Tamamen boş sütunları (hiç verisi olmayan tickerlar) kaldır
    before = prices.shape[1]
    prices = prices.dropna(axis=1, how="all")
    volume = volume.dropna(axis=1, how="all")
    dropped = before - prices.shape[1]
    if dropped:
        logger.warning("Hiç verisi olmayan %d ticker kaldırıldı.", dropped)

    # Ham veriyi kaydet
    RAW_PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW_PRICES_PATH)
    volume.to_csv(RAW_VOLUME_PATH)
    logger.info(
        "Ham fiyatlar kaydedildi (%d ticker, %d satır) -> %s",
        prices.shape[1],
        prices.shape[0],
        RAW_PRICES_PATH,
    )

    return prices


def clean_prices(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Düşük kapsama sahip tickerları kaldırır ve küçük boşlukları ileri doldurur.

    Adımlar
    -------
    1. Eksik değer oranı yüzde 20'yi aşan tickerları kaldır.
    2. En fazla 5 ardışık işlem gününe ait boşlukları ileri doldur.

    Parameters
    ----------
    prices_df:
        Ham düzeltilmiş kapanış fiyatları (tarih × ticker).

    Returns
    -------
    pd.DataFrame
        Aynı tarih indeksiyle temizlenmiş fiyatlar.
    """
    n_rows = len(prices_df)
    missing_ratio = prices_df.isna().mean()
    keep_mask = missing_ratio <= 0.20
    dropped_tickers = keep_mask[~keep_mask].index.tolist()

    if dropped_tickers:
        logger.warning(
            ">%%20 eksik değere sahip %d ticker kaldırılıyor: %s",
            len(dropped_tickers),
            dropped_tickers,
        )

    cleaned = prices_df.loc[:, keep_mask].copy()
    cleaned = cleaned.ffill(limit=5)

    logger.info(
        "clean_prices: %d → %d ticker hayatta kaldı (%d satır)",
        prices_df.shape[1],
        cleaned.shape[1],
        n_rows,
    )
    return cleaned


def compute_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Basit (aritmetik) günlük getirileri hesaplar.

    Parameters
    ----------
    prices_df:
        Temiz düzeltilmiş kapanış fiyatları (tarih × ticker).

    Returns
    -------
    pd.DataFrame
        İlk satırı düşürülmüş (NaN olacağından) günlük basit getiriler.
        Log getiri **değil**; ``prices_df.pct_change()`` kullanılır.
    """
    returns = prices_df.pct_change()
    returns = returns.iloc[1:]  # ilk NaN satırını kaldır
    logger.info(
        "compute_returns: %d işlem günü, %d ticker",
        returns.shape[0],
        returns.shape[1],
    )
    return returns


def select_universe(
    returns_df: pd.DataFrame,
    date: pd.Timestamp,
    lookback: int,
    top_n: int,
) -> list[str]:
    """Verilen yeniden dengeleme tarihi için likit evreni seçer.

    Hisseleri sıralamak üzere geriye bakış penceresindeki ortalama günlük
    dolar hacmi (fiyat × hacim) kullanılır; ardından pencerede en az
    ``MIN_HISTORY_DAYS`` getiri gözlemi olan ``top_n`` en likit ticker döndürülür.

    Parameters
    ----------
    returns_df:
        Günlük basit getiriler (tarih × ticker).
    date:
        Yeniden dengeleme tarihi. İleri görüş yanlılığını önlemek için
        yalnızca bu tarihten **kesinlikle önceki** veriler kullanılır.
    lookback:
        ``date``'ten geriye bakılacak işlem günü sayısı.
    top_n:
        Döndürülecek ticker sayısı.

    Returns
    -------
    list[str]
        Seçilen evren için ticker sembolleri (en fazla ``top_n`` hisse).
    """
    # Geriye bakış penceresini dilimleme (ileri görüş yok)
    window_returns = returns_df.loc[:date].iloc[-lookback:]

    # Filtre: en az MIN_HISTORY_DAYS adet NaN olmayan getiri gerekli
    obs_counts = window_returns.notna().sum()
    eligible = obs_counts[obs_counts >= MIN_HISTORY_DAYS].index.tolist()

    if not eligible:
        logger.warning("select_universe: %s tarihinde uygun ticker yok", date)
        return []

    # Dolar hacmine göre sıralama için hacim ve fiyat verilerini yükle
    try:
        volume = pd.read_csv(RAW_VOLUME_PATH, index_col=0, parse_dates=True)
        prices = pd.read_csv(RAW_PRICES_PATH, index_col=0, parse_dates=True)
    except FileNotFoundError:
        logger.warning(
            "Hacim/fiyat dosyaları bulunamadı; getiri-varyans sıralamasına geri dönülüyor."
        )
        # Yedek: getiri varyansına göre sırala (düşük = daha kararlı/likit vekil)
        eligible_df = window_returns[eligible]
        ranked = eligible_df.std().sort_values().head(top_n)
        return ranked.index.tolist()

    # Uygun tickerları hacim/fiyatta mevcut olanlarla kısıtla
    available = [t for t in eligible if t in volume.columns and t in prices.columns]
    if not available:
        logger.warning("select_universe: %s tarihinde hacim verisi olan ticker yok", date)
        return eligible[:top_n]

    vol_window = volume.loc[:date].iloc[-lookback:][available]
    px_window = prices.loc[:date].iloc[-lookback:][available]

    # Ortalama günlük dolar hacmi
    dollar_vol = (px_window * vol_window).mean()
    top_tickers = dollar_vol.sort_values(ascending=False).head(top_n).index.tolist()

    logger.debug("select_universe %s tarihinde: %d ticker seçildi", date, len(top_tickers))
    return top_tickers


def get_rebalance_dates(
    returns_df: pd.DataFrame,
    freq: str,
) -> list[pd.Timestamp]:
    """Geçerli işlem günlerine yapıştırılmış yeniden dengeleme tarihleri oluşturur.

    Verilen pandas frekans dizesini kullanarak tarih aralığı oluşturur ve
    her tarihi ``returns_df.index``'te mevcut en yakın **ilerleyen** işlem
    gününe yapıştırır. Returns indeksinin ötesindeki tarihler kaldırılır.

    Parameters
    ----------
    returns_df:
        Günlük basit getiriler (tarih × ticker). İndeksi geçerli işlem
        günleri kümesini tanımlar.
    freq:
        Pandas frekans dizesi, örn. ay başı için ``"MS"``.

    Returns
    -------
    list[pd.Timestamp]
        Her biri returns indeksinde mevcut olan, sıralı yeniden dengeleme
        zaman damgaları listesi.
    """
    trading_days = returns_df.index
    start = trading_days.min()
    end = trading_days.max()

    candidate_dates = pd.date_range(start=start, end=end, freq=freq)
    rebalance_dates = []

    for d in candidate_dates:
        # d'ye >= ilk geçerli işlem gününü bul
        future = trading_days[trading_days >= d]
        if len(future) == 0:
            continue
        rebalance_dates.append(future[0])

    # Tekrarlananları kaldır (iki aday aynı güne yapıştırılabilir)
    rebalance_dates = sorted(set(rebalance_dates))
    logger.info(
        "get_rebalance_dates: %s'den %s'e %d yeniden dengeleme tarihi",
        len(rebalance_dates),
        rebalance_dates[0] if rebalance_dates else "YOK",
        rebalance_dates[-1] if rebalance_dates else "YOK",
    )
    return rebalance_dates


def run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tam veri pipeline'ını yönetir.

    Ham veriyi indirir (veya önbellekten yükler), fiyatları temizler ve
    getirileri hesaplar. İşlenmiş DataFrame'ler ``data/processed/``'e kaydedilir.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(prices_df, returns_df)`` — temiz fiyatlar ve basit günlük getiriler.
    """
    # Önbelleğe alınmış işlenmiş veriyi kontrol et
    if PROCESSED_PRICES_PATH.exists() and PROCESSED_RETURNS_PATH.exists():
        logger.info("Önbelleğe alınmış işlenmiş veri yükleniyor: %s", DATA_DIR / "processed")
        prices_df = pd.read_csv(PROCESSED_PRICES_PATH, index_col=0, parse_dates=True)
        returns_df = pd.read_csv(PROCESSED_RETURNS_PATH, index_col=0, parse_dates=True)
        logger.info(
            "Yüklendi: %d ticker, %d fiyat satırı, %d getiri satırı",
            prices_df.shape[1],
            prices_df.shape[0],
            returns_df.shape[0],
        )
        return prices_df, returns_df

    # --- Adım 1: İndir ---
    if RAW_PRICES_PATH.exists():
        logger.info("Ham fiyatlar önbellekten yükleniyor: %s", RAW_PRICES_PATH)
        raw_prices = pd.read_csv(RAW_PRICES_PATH, index_col=0, parse_dates=True)
    else:
        raw_prices = download_raw_prices(BIST100_TICKERS, BACKTEST_START, BACKTEST_END)

    # --- Adım 2: Temizle ---
    prices_df = clean_prices(raw_prices)

    # --- Adım 3: Getiriler ---
    returns_df = compute_returns(prices_df)

    # --- İşlenmiş veriyi kaydet ---
    PROCESSED_PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices_df.to_csv(PROCESSED_PRICES_PATH)
    returns_df.to_csv(PROCESSED_RETURNS_PATH)
    logger.info("İşlenmiş veri kaydedildi: %s", DATA_DIR / "processed")

    return prices_df, returns_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    prices, returns = run_pipeline()
    print(f"\nFiyatlar boyutu : {prices.shape}")
    print(f"Getiriler boyutu: {returns.shape}")
    print(f"\nTarih aralığı   : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"Tickerlar       : {returns.columns.tolist()}")
