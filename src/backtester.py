"""BIST100 portföy optimizasyonu için ileriye dönük walk-forward backtesting motoru."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from config.settings import (
    LOOKBACK_DAYS,
    REBALANCE_FREQ,
    TOP_N_STOCKS,
    TRANSACTION_COST_BPS,
)
from src.data_pipeline import get_rebalance_dates, select_universe
from src.models.base import BaseModel

logger = logging.getLogger(__name__)


def run_backtest(
    model: BaseModel,
    returns_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verilen portföy modeli için walk-forward backtest çalıştırır.

    Her aylık yeniden dengeleme tarihinde motor:
    1. Likit evreni seçer (dolar hacmine göre en üst ``TOP_N_STOCKS``).
    2. O evren için geriye bakış penceresi getirilerini çıkarır.
    3. Hedef ağırlıkları elde etmek için ``model.get_weights()`` çağırır.
    4. Devir hızı ve işlem maliyetlerini hesaplar.
    5. Ağırlıkların piyasa hareketleriyle sürüklenmesine izin vererek
       yeniden dengeleme tarihleri arasında günlük portföy getirilerini simüle eder.

    Parameters
    ----------
    model:
        ``get_weights`` uygulayan :class:`~src.models.base.BaseModel` örneği.
    returns_df:
        Tam günlük basit getiriler DataFrame'i (tarihler × tickerlar).

    Returns
    -------
    dict
        Anahtarlar:
        - ``daily_returns`` — portföy günlük getirilerinin pd.Series'i.
        - ``cumulative_returns`` — kümülatif brüt getirilerin pd.Series'i.
        - ``weights_history`` — pd.DataFrame (yeniden dengeleme tarihleri × tickerlar).
        - ``turnover_history`` — her yeniden dengelemede devir hızının pd.Series'i.
        - ``transaction_costs`` — her yeniden dengelemede maliyet sürüklenmesinin pd.Series'i.
    """
    trading_days = returns_df.index
    rebalance_dates = get_rebalance_dates(returns_df, REBALANCE_FREQ)

    # Çıktı kapları
    daily_ret_list: list[pd.Series] = []
    weights_rows: dict[pd.Timestamp, pd.Series] = {}
    turnover_rows: dict[pd.Timestamp, float] = {}
    tc_rows: dict[pd.Timestamp, float] = {}

    # Mevcut pozisyonlar: ticker -> ağırlık (yeniden dengelemelerde sürüklenebilir)
    current_weights: pd.Series = pd.Series(dtype=float)

    for i, reb_date in enumerate(tqdm(rebalance_dates, desc=model.name, ncols=80)):
        # ------------------------------------------------------------------
        # 1. Evreni seç
        # ------------------------------------------------------------------
        universe = select_universe(returns_df, reb_date, LOOKBACK_DAYS, TOP_N_STOCKS)
        if not universe:
            logger.warning("Boş evren: %s — yeniden dengeleme atlanıyor.", reb_date)
            continue

        # ------------------------------------------------------------------
        # 2. Geriye bakış penceresini çıkar
        # ------------------------------------------------------------------
        lookback_returns = (
            returns_df[universe].loc[:reb_date].iloc[-LOOKBACK_DAYS:]
        )
        # Pencere içinde tamamen NaN olan sütunları kaldır
        lookback_returns = lookback_returns.dropna(axis=1, how="all")
        universe = lookback_returns.columns.tolist()

        if not universe:
            logger.warning("Kullanılabilir getiri verisi yok: %s — atlanıyor.", reb_date)
            continue

        # ------------------------------------------------------------------
        # 3. Hedef ağırlıkları hesapla
        # ------------------------------------------------------------------
        try:
            target_weights = model.get_weights(lookback_returns)
            # Ağırlık doğrulama
            if target_weights.isnull().any() or (target_weights < 0).any():
                raise ValueError("Ağırlıklar NaN veya negatif değer içeriyor.")
            weight_sum = target_weights.sum()
            if abs(weight_sum - 1.0) > 1e-4:
                raise ValueError(f"Ağırlıklar {weight_sum:.6f}'e toplandı, 1.0 olmalı.")
        except Exception as exc:
            logger.warning(
                "model.get_weights() başarısız oldu: %s (%s) — eşit ağırlığa dönülüyor.",
                reb_date,
                exc,
            )
            target_weights = pd.Series(
                1.0 / len(universe), index=universe
            )

        # ------------------------------------------------------------------
        # 4. Evren değişikliklerini işle — çıkarılan hisseleri tasfiye et
        # ------------------------------------------------------------------
        new_universe_set = set(target_weights.index)
        if not current_weights.empty:
            # Eski ağırlıkları yeni evrene hizala (çıkarılan hisseler → 0)
            old_aligned = current_weights.reindex(target_weights.index).fillna(0.0)
        else:
            old_aligned = pd.Series(0.0, index=target_weights.index)

        # old_aligned'ı yeniden normalleştir (çıkarılan hisse ağırlıklarını hesaba katar)
        if old_aligned.sum() > 0:
            old_aligned = old_aligned / old_aligned.sum()

        # ------------------------------------------------------------------
        # 5. Devir hızı ve işlem maliyetleri
        # ------------------------------------------------------------------
        turnover = (target_weights - old_aligned).abs().sum()
        tc = turnover * TRANSACTION_COST_BPS / 10_000

        turnover_rows[reb_date] = turnover
        tc_rows[reb_date] = tc
        weights_rows[reb_date] = target_weights

        # ------------------------------------------------------------------
        # 6. Bir sonraki yeniden dengelemeye kadar günlük getirileri simüle et
        # ------------------------------------------------------------------
        next_reb = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else None

        # Elde tutma dönemi günleri: reb_date'ten next_reb'e kadar (next_reb dahil değil)
        holding_start_idx = trading_days.get_loc(reb_date)
        if next_reb is not None and next_reb in trading_days:
            holding_end_idx = trading_days.get_loc(next_reb)
        else:
            holding_end_idx = len(trading_days)

        holding_days = trading_days[holding_start_idx:holding_end_idx]

        # Yeniden dengeleme gününde işlem maliyeti sürüklenmesini uygula
        drifting_weights = target_weights.copy()

        for t, day in enumerate(holding_days):
            # Evrendeki hisseler için gün getirileri
            day_returns = returns_df.loc[day, drifting_weights.index].fillna(0.0)

            if t == 0:
                # Elde tutma döneminin ilk günü: işlem maliyetini düş
                port_ret = float((drifting_weights * day_returns).sum()) - tc
            else:
                port_ret = float((drifting_weights * day_returns).sum())

            daily_ret_list.append(pd.Series([port_ret], index=[day]))

            # Ağırlıkların piyasa ile sürüklenmesine izin ver
            new_values = drifting_weights * (1.0 + day_returns)
            total = new_values.sum()
            if total > 0:
                drifting_weights = new_values / total
            # aksi halde önceki ağırlıkları koru (makul verilerle gerçekleşmemeli)

        current_weights = drifting_weights

    if not daily_ret_list:
        raise RuntimeError("Backtest günlük getiri üretmedi — veriyi kontrol edin.")

    daily_returns = pd.concat(daily_ret_list).sort_index()
    # Tekrarlanan tarihleri kaldır (elde tutma dönemleri kenar durumlarında örtüşebilir)
    daily_returns = daily_returns[~daily_returns.index.duplicated(keep="first")]

    cumulative_returns = (1.0 + daily_returns).cumprod()

    weights_history = pd.DataFrame(weights_rows).T.fillna(0.0)
    turnover_history = pd.Series(turnover_rows, name="turnover")
    transaction_costs = pd.Series(tc_rows, name="transaction_cost")

    logger.info(
        "'%s' için backtest tamamlandı: %d işlem günü, %.1f%% toplam getiri.",
        model.name,
        len(daily_returns),
        (cumulative_returns.iloc[-1] - 1.0) * 100,
    )

    return {
        "daily_returns": daily_returns,
        "cumulative_returns": cumulative_returns,
        "weights_history": weights_history,
        "turnover_history": turnover_history,
        "transaction_costs": transaction_costs,
    }
