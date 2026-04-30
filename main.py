"""BIST100 Portföy Optimizasyonu -- Ana Orkestratör

Tüm (veya bir alt küme) portföy modellerini walk-forward backtest motoruyla çalıştırır,
performans metriklerini hesaplar ve sonuçları diske kaydeder.

Usage
-----
    python main.py                         # 11 modelin tamamını çalıştır
    python main.py --models EW IV HRP      # belirli modelleri çalıştır
    python main.py --skip-download         # veri indirmeyi atla, önbelleği kullan
    python main.py --models EW --skip-download
"""

import argparse
import json
import logging
import pickle
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from config.settings import RESULTS_DIR
from src.backtester import run_backtest
from src.data_pipeline import run_pipeline
from src.metrics import compute_metrics, generate_summary_table

# ---------------------------------------------------------------------------
# Model importları
# ---------------------------------------------------------------------------
from src.models.ew import EqualWeight
from src.models.iv import InverseVolatility
from src.models.min_variance import MinVariance
from src.models.max_sharpe import MaxSharpe
from src.models.mpt_lw import MinVarianceLW
from src.models.hrp import HRP
from src.models.hrp_mi import HRPMI
from src.models.hrp_lw import HRPLW
from src.models.hrp_rmt import HRPRMT
from src.models.xgb_hrp import XGBHRPModel
from src.models.xgb_hrp_optuna import XGBHRPOptunaModel
from src.models.xgb_hrp_optuna_wf import XGBHRPOptunaWFModel
from src.models.hrp_regime import HRPRegime

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model kaydı
# ---------------------------------------------------------------------------
ALL_MODELS = {
    "EW": EqualWeight,
    "IV": InverseVolatility,
    "MPT_MV": MinVariance,
    "MPT_SR": MaxSharpe,
    "MPT_LW": MinVarianceLW,
    "HRP_BASE": HRP,
    "HRP_MI": HRPMI,
    "HRP_LW": HRPLW,
    "HRP_RMT": HRPRMT,
    "HRP_XGB": XGBHRPModel,
    "HRP_XGB_OPTUNA": XGBHRPOptunaModel,
    "HRP_XGB_OPTUNA_WF": XGBHRPOptunaWFModel,
    "HRP_REG": HRPRegime,
}

# ---------------------------------------------------------------------------
# Çıktı dizinleri
# ---------------------------------------------------------------------------
RETURNS_DIR = RESULTS_DIR / "returns"
WEIGHTS_DIR = RESULTS_DIR / "weights"
REPORTS_DIR = RESULTS_DIR / "reports"


def _ensure_output_dirs() -> None:
    """Çıktı dizinleri mevcut değilse oluşturur."""
    for d in (RETURNS_DIR, WEIGHTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _save_model_results(
    name: str,
    backtest_result: dict,
    metrics_dict: dict,
) -> None:
    """Tek bir modelin backtest çıktılarını diske kaydeder.

    Üç dosya kaydeder:
    - results/returns/{name}_returns.csv   (günlük portföy getirileri)
    - results/weights/{name}_weights.pkl   (ağırlık geçmişi DataFrame'i)
    - results/reports/{name}_metrics.json  (performans metrikleri)

    Parameters
    ----------
    name:
        Dosya adlarında kullanılan kısa model tanımlayıcısı.
    backtest_result:
        ``run_backtest``'ten gelen çıktı sözlüğü.
    metrics_dict:
        ``compute_metrics``'ten gelen çıktı sözlüğü.
    """
    # Günlük getiriler
    returns_path = RETURNS_DIR / f"{name}_returns.csv"
    backtest_result["daily_returns"].to_csv(returns_path, header=True)
    logger.info("Getiriler kaydedildi -> %s", returns_path)

    # Ağırlık geçmişi (pickle tam DataFrame doğruluğunu korur)
    weights_path = WEIGHTS_DIR / f"{name}_weights.pkl"
    with open(weights_path, "wb") as f:
        pickle.dump(backtest_result["weights_history"], f)
    logger.info("Ağırlıklar kaydedildi -> %s", weights_path)

    # Devir hızı geçmişini de pickle içinde ağırlıklarla birlikte kaydet
    turnover_path = WEIGHTS_DIR / f"{name}_turnover.pkl"
    with open(turnover_path, "wb") as f:
        pickle.dump(backtest_result["turnover_history"], f)

    # Metrikler JSON
    metrics_path = REPORTS_DIR / f"{name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2, default=str)
    logger.info("Metrikler kaydedildi -> %s", metrics_path)


def _save_summary_table(summary_df: pd.DataFrame) -> None:
    """Birleşik özet tabloyu CSV olarak kaydeder.

    Parameters
    ----------
    summary_df:
        Sütunları modeller, satırları metrikler olan DataFrame.
    """
    summary_path = REPORTS_DIR / "summary_table.csv"
    summary_df.to_csv(summary_path)
    logger.info("Özet tablo kaydedildi -> %s", summary_path)


def _format_time(seconds: float) -> str:
    """Geçen saniyeleri okunabilir bir dizeye biçimlendirir.

    Parameters
    ----------
    seconds:
        Saniye cinsinden geçen süre.

    Returns
    -------
    str
        Biçimlendirilmiş dize, örn. ``"2d 34.5s"`` veya ``"12.3s"``.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}d {secs:.1f}s"


def parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır.

    Returns
    -------
    argparse.Namespace
        ``models`` ve ``skip_download`` özniteliklerine sahip ayrıştırılmış argümanlar.
    """
    parser = argparse.ArgumentParser(
        description="BIST100 Portföy Optimizasyonu -- tüm modeller için backtest çalıştır.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Kullanılabilir modeller:\n  "
            + ", ".join(ALL_MODELS.keys())
            + "\n\nÖrnekler:\n"
            "  python main.py                         # tüm modeller\n"
            "  python main.py --models EW IV HRP_BASE # alt küme\n"
            "  python main.py --skip-download          # önbelleğe alınmış veriyi kullan\n"
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help=(
            "Çalıştırılacak model anahtarları (varsayılan: tümü). "
            f"Seçenekler: {', '.join(ALL_MODELS.keys())}"
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        default=False,
        help="Veri indirmeyi atla ve önbelleğe alınmış/işlenmiş veriyi kullan.",
    )
    return parser.parse_args()


def main() -> None:
    """Ana giriş noktası: argümanları ayrıştır, veriyi yükle, modelleri çalıştır, sonuçları kaydet."""
    # ------------------------------------------------------------------
    # 0. Kurulum
    # ------------------------------------------------------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args()
    _ensure_output_dirs()

    # Hangi modellerin çalıştırılacağını belirle
    if args.models is not None:
        invalid = [m for m in args.models if m not in ALL_MODELS]
        if invalid:
            logger.error(
                "Bilinmeyen model anahtarı(ları): %s. Kullanılabilir: %s",
                invalid,
                list(ALL_MODELS.keys()),
            )
            sys.exit(1)
        model_keys = args.models
    else:
        model_keys = list(ALL_MODELS.keys())

    logger.info(
        "%d model çalıştırılacak: %s",
        len(model_keys),
        ", ".join(model_keys),
    )

    # ------------------------------------------------------------------
    # 1. Veri pipeline'ı
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("ADIM 1: Veri Pipeline'ı")
    logger.info("=" * 60)

    t0_data = time.time()
    try:
        _prices_df, returns_df = run_pipeline()
    except Exception as exc:
        logger.error("Veri pipeline'ı başarısız oldu: %s", exc)
        logger.error(traceback.format_exc())
        sys.exit(1)
    dt_data = time.time() - t0_data

    logger.info(
        "Veri yüklendi: %d işlem günü, %d ticker (%.1fs)",
        returns_df.shape[0],
        returns_df.shape[1],
        dt_data,
    )

    # ------------------------------------------------------------------
    # 2. Her modeli çalıştır
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("ADIM 2: Modelleri Backtest Et")
    logger.info("=" * 60)

    all_backtest_results: dict[str, dict] = {}
    all_metrics: dict[str, dict] = {}
    timings: dict[str, float] = {}
    failures: dict[str, str] = {}

    # Bilgi oranı hesabı için EW'yi kıyaslama olarak kullanacağız
    benchmark_returns = None

    for idx, key in enumerate(model_keys, start=1):
        model_cls = ALL_MODELS[key]
        logger.info("-" * 60)
        logger.info(
            "[%d/%d] Model çalıştırılıyor: %s (%s)",
            idx,
            len(model_keys),
            key,
            model_cls.__name__,
        )
        logger.info("-" * 60)

        t0_model = time.time()
        try:
            # Model örneği oluştur
            model_instance = model_cls()

            # Backtest çalıştır
            bt_result = run_backtest(model_instance, returns_df)

            # Bu EW ise kıyaslama olarak sakla
            if key == "EW":
                benchmark_returns = bt_result["daily_returns"]

            # Metrikleri hesapla (varsa EW'ye karşı bilgi oranı)
            metrics = compute_metrics(bt_result, benchmark_returns)

            # Sonuçları sakla
            all_backtest_results[key] = bt_result
            all_metrics[key] = metrics

            # Bireysel model sonuçlarını kaydet
            _save_model_results(key, bt_result, metrics)

            dt_model = time.time() - t0_model
            timings[key] = dt_model

            # Temel metrikleri logla
            logger.info(
                "  %s %s içinde tamamlandı -- "
                "CAGR: %.2f%%, Vol: %.2f%%, Sharpe: %.3f, MaxDD: %.2f%%",
                key,
                _format_time(dt_model),
                metrics["cagr"] * 100,
                metrics["annual_volatility"] * 100,
                metrics["sharpe_ratio"],
                metrics["max_drawdown"] * 100,
            )

        except Exception as exc:
            dt_model = time.time() - t0_model
            timings[key] = dt_model
            failures[key] = str(exc)
            logger.error(
                "  %s %s sonra BAŞARISIZ oldu: %s",
                key,
                _format_time(dt_model),
                exc,
            )
            logger.error(traceback.format_exc())
            continue

    # ------------------------------------------------------------------
    # 3. Bilgi oranı için EW kıyaslamasıyla metrikleri yeniden hesapla
    # ------------------------------------------------------------------
    if benchmark_returns is not None and len(all_backtest_results) > 1:
        logger.info("EW kıyaslamasıyla bilgi oranı için metrikler yeniden hesaplanıyor...")
        for key, bt_result in all_backtest_results.items():
            metrics = compute_metrics(bt_result, benchmark_returns)
            all_metrics[key] = metrics
            # Güncellenmiş metrikleri yeniden kaydet
            metrics_path = REPORTS_DIR / f"{key}_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # 4. Özet tablo
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("ADIM 3: Özet Tablo")
    logger.info("=" * 60)

    if all_backtest_results:
        summary_df = generate_summary_table(
            all_backtest_results,
            benchmark_returns=benchmark_returns,
        )
        _save_summary_table(summary_df)

        # Özeti konsola yazdır
        logger.info("\n%s", summary_df.to_string())
    else:
        logger.warning("Başarılı model çalışması yok -- özet tablo oluşturulmadı.")

    # ------------------------------------------------------------------
    # 5. Nihai rapor
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("ÇALIŞMA ÖZETİ")
    logger.info("=" * 60)

    total_time = sum(timings.values()) + dt_data
    logger.info("Veri pipeline'ı: %s", _format_time(dt_data))

    for key in model_keys:
        status = "TAMAM" if key not in failures else "BAŞARISIZ"
        t = timings.get(key, 0.0)
        logger.info("  %-10s : %s (%s)", key, status, _format_time(t))

    logger.info("Toplam çalışma süresi: %s", _format_time(total_time))
    logger.info(
        "Sonuçlar: %d başarılı, %d başarısız, toplam %d",
        len(all_backtest_results),
        len(failures),
        len(model_keys),
    )

    if failures:
        logger.warning("Başarısız modeller: %s", list(failures.keys()))
        for key, err in failures.items():
            logger.warning("  %s: %s", key, err)

    logger.info("Çıktı dizini: %s", RESULTS_DIR)
    logger.info("Tamamlandı.")


if __name__ == "__main__":
    main()
