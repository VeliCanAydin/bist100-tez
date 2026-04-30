"""Walk-Forward Optuna ile XGBoost Hiperparametre Optimizasyonu (XGB_HRP_OPTUNA_WF).

XGBHRPOptunaModel'in geliştirilmiş varyantı. Tek seferlik tuning yerine
periyodik olarak yeniden tune eder, böylece zaman içindeki piyasa rejimi
değişimlerine adapte olur.

Sofistikasyon eksenleri
-----------------------
1. **Periyodik retuning**: Her ``retune_every`` rebalance'ta (varsayılan
   12 -- yıllık) Optuna yeniden çalışır. İlk çağrıda da bir tuning yapılır.
2. **Genişleyen pencere CV**: ``TimeSeriesSplit(n_splits=5)`` her tuning
   olayı içinde doğal olarak genişleyen pencere çapraz doğrulaması yapar
   (her fold'un eğitim seti büyür, doğrulama seti aynı boyutta kalır).
3. **Tarihsel veri kullanımı**: Her tuning, o ana kadarki en güncel
   252 günlük lookback panelini (yani ``returns`` matrisinin tamamını)
   kullanır. Backtester yapısı gereği daha uzun bir geçmişe erişim yoktur,
   ancak periyodik retuning sayesinde zaman içinde tüm rejimler "görülmüş"
   olur.
4. **Tuning geçmişi**: Bulunan parametreler ve CV MAE'leri ``self
   ._tuning_history`` listesinde tutulur ve ``results/reports/`` altına
   JSON olarak kaydedilir -- tez analizi için.

Tasarım kararı: yeni bir tuning olayı tetiklendiğinde ``_best_params``
sıfırlanır ve ebeveyn ``_train_predict`` zaten ``None`` durumunda
yeniden tune ettiği için akış doğal olarak devam eder.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import RANDOM_SEED, RESULTS_DIR
from src.models.xgb_hrp import _MIN_PANEL_ROWS
from src.models.xgb_hrp_optuna import XGBHRPOptunaModel, _FEATURE_COLS

logger = logging.getLogger(__name__)


class XGBHRPOptunaWFModel(XGBHRPOptunaModel):
    """HRP_XGB_OPTUNA_WF: Walk-forward periyodik retuning ile XGBoost+HRP.

    Her ``retune_every`` rebalance çağrısında Optuna'yı yeniden çalıştırır.
    Sabit-parametreli sürümün aksine, piyasa rejimi değişimlerini takip
    edebilir.

    Parameters
    ----------
    linkage_method:
        Hiyerarşik kümeleme bağlantı yöntemi. Varsayılan ``"single"``.
    retune_every:
        İki tuning arasındaki rebalance sayısı. 12 = yıllık (aylık
        rebalance varsayımıyla). Varsayılan 12.
    n_trials:
        Her Optuna optimizasyon olayında deneme sayısı. Varsayılan 50.
    """

    def __init__(
        self,
        linkage_method: str = "single",
        retune_every: int = 12,
        n_trials: int = 50,
    ) -> None:
        super().__init__(linkage_method=linkage_method)
        self.name = "XGB_HRP_OPTUNA_WF"
        self._retune_every = int(retune_every)
        self._n_trials = int(n_trials)
        self._call_count: int = 0
        self._tuning_history: list[dict] = []
        self._history_path = (
            Path(RESULTS_DIR) / "reports" / "HRP_XGB_OPTUNA_WF_tuning_history.json"
        )

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------

    def _should_retune(self) -> bool:
        """Mevcut çağrıda yeniden tune yapılması gerekip gerekmediğini söyler.

        İlk çağrıda zaten ``_best_params is None`` olduğu için doğal olarak
        tune edilir. Bu fonksiyon yalnızca *sonraki* tetiklemeleri kontrol
        eder.
        """
        if self._call_count <= 1:
            return False
        return (self._call_count - 1) % self._retune_every == 0

    def _save_history(self) -> None:
        """Tuning geçmişini JSON olarak diske yazar."""
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._history_path.open("w", encoding="utf-8") as f:
                json.dump(self._tuning_history, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.warning(
                "XGB_HRP_OPTUNA_WF: Tuning geçmişi yazılamadı (%s).", exc
            )

    # ------------------------------------------------------------------
    # Optuna ile tune (override: parametrik n_trials + history tracking)
    # ------------------------------------------------------------------

    def _tune_with_optuna(self, labelled: pd.DataFrame) -> dict:
        """Ebeveynin metoduna benzer; n_trials parametrik ve tuning olayını kayıt eder."""
        import optuna
        from sklearn.metrics import mean_absolute_error
        from sklearn.model_selection import TimeSeriesSplit

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        data = labelled.sort_values("date_idx").reset_index(drop=True)
        X = data[_FEATURE_COLS].values
        y = data["target"].values

        tscv = TimeSeriesSplit(n_splits=5)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "random_state": RANDOM_SEED,
                "verbosity": 0,
            }

            mae_scores: list[float] = []
            for train_idx, val_idx in tscv.split(X):
                mdl = XGBRegressor(**params)
                mdl.fit(X[train_idx], y[train_idx], verbose=False)
                preds = mdl.predict(X[val_idx])
                mae_scores.append(mean_absolute_error(y[val_idx], preds))

            return float(np.mean(mae_scores))

        logger.info(
            "XGB_HRP_OPTUNA_WF: Tuning #%d başlıyor (çağrı #%d, %d deneme, "
            "%d eğitim satırı, TimeSeriesSplit n_splits=5).",
            len(self._tuning_history) + 1,
            self._call_count,
            self._n_trials,
            len(data),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED + self._call_count),
        )
        study.optimize(objective, n_trials=self._n_trials, show_progress_bar=False)

        best = dict(study.best_params)
        best["random_state"] = RANDOM_SEED
        best["verbosity"] = 0

        # Tuning olayını kayda al
        self._tuning_history.append(
            {
                "tune_idx": len(self._tuning_history) + 1,
                "call_idx": self._call_count,
                "n_train_rows": int(len(data)),
                "cv_mae": float(study.best_value),
                "params": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                           for k, v in study.best_params.items()},
            }
        )
        self._save_history()

        logger.info(
            "XGB_HRP_OPTUNA_WF: Tuning #%d tamamlandı. CV MAE=%.6f. Parametreler: %s",
            len(self._tuning_history),
            study.best_value,
            best,
        )
        return best

    # ------------------------------------------------------------------
    # _train_predict override: retune tetikleyicisi
    # ------------------------------------------------------------------

    def _train_predict(self, returns: pd.DataFrame) -> Optional[pd.Series]:
        """Çağrı sayacını artırır, gerekiyorsa cache'i sıfırlayıp ebeveyne devreder.

        ``_best_params`` ``None`` olduğunda ebeveyn doğal olarak yeniden
        tune eder; biz de planlı zamanlarda bu cache'i sıfırlayarak retune
        tetikliyoruz.
        """
        self._call_count += 1
        if self._should_retune():
            logger.info(
                "XGB_HRP_OPTUNA_WF: Çağrı #%d -- planlı yeniden tune (her %d çağrıda bir).",
                self._call_count,
                self._retune_every,
            )
            self._best_params = None
        return super()._train_predict(returns)
