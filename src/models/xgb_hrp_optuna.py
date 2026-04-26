"""XGBoost + HRP Optuna ile Hiperparametre Optimizasyonu (XGB_HRP_OPTUNA).

XGBHRPModel'i miras alır; sabit hiperparametreler yerine ilk çağrıda
Optuna (TPE tabanlı Bayesian optimizasyon) aracılığıyla otomatik olarak
tune edilen parametreler kullanır. Bulunan parametreler backtest boyunca
önbelleğe alınır (her backtest run'da bir kez tune olur).

Not: PyCaret, bu projenin bağımlılıklarıyla (pandas>=2.3, Python 3.14)
uyumsuz olduğundan (pandas<2.2.0 gerektirir) Optuna tercih edilmiştir.
Optuna aynı Bayesian/TPE hiperparametre optimizasyonunu sağlar ve
scikit-learn TimeSeriesSplit ile zamansal doğrulamayı destekler.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import RANDOM_SEED
from src.models.xgb_hrp import XGBHRPModel, _MIN_PANEL_ROWS, _FORWARD_DAYS

logger = logging.getLogger(__name__)

_FEATURE_COLS = [
    "momentum_21", "momentum_63", "momentum_126",
    "volatility_21", "volatility_63",
    "skewness_63", "kurtosis_63",
    "max_drawdown_63", "mean_reversion",
    "relative_strength",
]

_N_TRIALS = 50  # Optuna deneme sayısı (artırmak daha iyi parametre bulur, daha yavaştır)


class XGBHRPOptunaModel(XGBHRPModel):
    """HRP_XGB_OPTUNA: Optuna ile tune edilmiş XGBoost hiperparametreleri.

    İlk ``get_weights()`` çağrısında Optuna'nın TPE (Tree-structured Parzen
    Estimator) algoritmasıyla XGBoost hiperparametrelerini optimize eder;
    sonraki çağrılarda bulunan parametreleri tekrar kullanır.

    Optuna başarısız olursa ebeveyn sınıfın sabit parametrelerine geri döner
    ve XGBoost eğitimi başarısız olursa saf HRP'ye düşer.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        """XGB-HRP-Optuna modelini başlatır.

        Parameters
        ----------
        linkage_method:
            Hiyerarşik kümeleme için bağlantı yöntemi. Varsayılan ``"single"``.
        """
        super().__init__(linkage_method=linkage_method)
        self.name = "XGB_HRP_OPTUNA"
        self._best_params: Optional[dict] = None  # İlk çağrıda Optuna tarafından doldurulur

    # ----------------------------------------------------------------
    # Optuna ile hiperparametre optimizasyonu
    # ----------------------------------------------------------------

    def _tune_with_optuna(self, labelled: pd.DataFrame) -> dict:
        """Optuna ile XGBoost hiperparametrelerini optimize eder.

        TimeSeriesSplit ile zamansal doğrulama yaparak MAE'yi minimize eden
        parametreleri arar.

        Parameters
        ----------
        labelled:
            Özellik sütunları ve ``"target"`` içeren etiketlenmiş panel.
            ``"date_idx"`` sütunu zamansal sıralamada kullanılır.

        Returns
        -------
        dict
            XGBRegressor'a geçirilecek optimum hiperparametre sözlüğü.
        """
        import optuna
        from sklearn.metrics import mean_absolute_error
        from sklearn.model_selection import TimeSeriesSplit

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        data = labelled.sort_values("date_idx").reset_index(drop=True)
        X = data[_FEATURE_COLS].values
        y = data["target"].values

        tscv = TimeSeriesSplit(n_splits=5)

        def objective(trial: optuna.Trial) -> float:
            """Tek bir Optuna denemesi için çapraz doğrulama MAE'sini döndürür."""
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
            "XGB_HRP_OPTUNA: Optuna ile hiperparametre optimizasyonu başlıyor "
            "(%d deneme, TimeSeriesSplit n_splits=5)...",
            _N_TRIALS,
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=_N_TRIALS, show_progress_bar=False)

        best = dict(study.best_params)
        best["random_state"] = RANDOM_SEED
        best["verbosity"] = 0

        logger.info(
            "XGB_HRP_OPTUNA: Optimizasyon tamamlandı. "
            "En iyi CV MAE: %.6f. Parametreler: %s",
            study.best_value,
            best,
        )
        return best

    # ----------------------------------------------------------------
    # Walk-forward XGBoost eğitimi ve tahmini (Optuna parametreleriyle)
    # ----------------------------------------------------------------

    def _train_predict(self, returns: pd.DataFrame) -> Optional[pd.Series]:
        """XGBoost'u eğitir; ilk çağrıda Optuna ile parametreleri optimize eder.

        XGBHRPModel._train_predict ile aynı akış. Tek fark: ilk çağrıda
        sabit ``_xgb_params`` yerine Optuna tarafından bulunan parametreler
        kullanılır. Optuna başarısız olursa ebeveynin sabit parametrelerine
        geri dönülür.

        Parameters
        ----------
        returns:
            Günlük basit getiriler DataFrame'i, boyut ``(T, N)``.

        Returns
        -------
        pd.Series veya None
            Her ticker için tahmin edilen sonraki ay getirisi.
            Eğitim gerçekleştirilemezse ``None`` döndürür.
        """
        tickers = returns.columns.tolist()
        T = len(returns)

        # ----- 1. Özellikler -----
        panel = self._engineer_features(returns)
        if len(panel) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP_OPTUNA: panel yalnızca %d satır içeriyor (gerekli %d); "
                "saf HRP'ye geri dönülüyor.",
                len(panel),
                _MIN_PANEL_ROWS,
            )
            return None

        # ----- 2. Hedef: 21 günlük ileriye dönük getiri -----
        fwd_returns: dict[str, pd.Series] = {}
        for ticker in tickers:
            r = returns[ticker]
            fwd_simple = pd.Series(np.nan, index=r.index)
            for t in range(T - _FORWARD_DAYS):
                fwd_simple.iloc[t] = (
                    (1 + r.iloc[t + 1 : t + 1 + _FORWARD_DAYS]).prod() - 1
                )
            fwd_returns[ticker] = fwd_simple

        target_values = []
        for _, row in panel.iterrows():
            tk = row["ticker"]
            di = int(row["date_idx"])
            target_values.append(fwd_returns[tk].iloc[di])
        panel["target"] = target_values

        # ----- 3. Bölme: etiketli ve tahmin satırları -----
        labelled = panel.dropna(subset=["target"]).copy()
        max_date_idx = panel["date_idx"].max()
        pred_rows = panel[panel["date_idx"] == max_date_idx].copy()

        if len(labelled) < _MIN_PANEL_ROWS:
            logger.warning(
                "XGB_HRP_OPTUNA: yalnızca %d etiketli satır (gerekli %d); "
                "saf HRP'ye geri dönülüyor.",
                len(labelled),
                _MIN_PANEL_ROWS,
            )
            return None

        # ----- 3b. İlk çağrıda Optuna ile parametreleri bul, sonra cache'i kullan -----
        if self._best_params is None:
            try:
                self._best_params = self._tune_with_optuna(labelled)
            except Exception as exc:
                logger.error(
                    "XGB_HRP_OPTUNA: Optuna optimizasyonu başarısız oldu (%s); "
                    "varsayılan hiperparametreler kullanılıyor.",
                    exc,
                )
                self._best_params = dict(self._xgb_params)

        # ----- 4. Zamansal bölme: ilk %80 eğitim, son %20 erken durdurma doğrulaması -----
        labelled = labelled.sort_values("date_idx").reset_index(drop=True)
        split_idx = int(len(labelled) * 0.8)

        X_train = labelled.iloc[:split_idx][_FEATURE_COLS].values
        y_train = labelled.iloc[:split_idx]["target"].values
        X_val = labelled.iloc[split_idx:][_FEATURE_COLS].values
        y_val = labelled.iloc[split_idx:]["target"].values

        X_pred = pred_rows[_FEATURE_COLS].values

        # ----- 5. Eğit ve tahmin et -----
        try:
            model = XGBRegressor(**self._best_params, early_stopping_rounds=20)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            importances = model.feature_importances_
            fi = sorted(
                zip(_FEATURE_COLS, importances),
                key=lambda x: x[1],
                reverse=True,
            )
            fi_str = ", ".join(f"{name}={imp:.3f}" for name, imp in fi[:5])
            logger.info(
                "XGB_HRP_OPTUNA özellik önem dereceleri (ilk 5): %s", fi_str
            )

            predictions = model.predict(X_pred)
            return pd.Series(predictions, index=pred_rows["ticker"].values)

        except Exception as exc:
            logger.error(
                "XGB_HRP_OPTUNA: XGBoost eğitimi başarısız oldu (%s); "
                "saf HRP'ye geri dönülüyor.",
                exc,
            )
            return None
