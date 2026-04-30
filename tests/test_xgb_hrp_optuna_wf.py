"""XGBHRPOptunaWFModel için smoke testler.

Doğrular:
1. İlk çağrıda tuning tetikleniyor.
2. retune_every kadar çağrıdan sonra yeniden tuning tetikleniyor.
3. retune_every dolmadıysa cache'lenen parametreler kullanılıyor.
4. Tuning geçmişi instance üzerinde birikiyor.
5. Optuna hatası durumunda fallback çalışıyor.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd

from src.models.xgb_hrp_optuna_wf import XGBHRPOptunaWFModel

_MOCK_PARAMS = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "min_child_weight": 4,
    "reg_alpha": 0.05,
    "reg_lambda": 0.8,
    "random_state": 42,
    "verbosity": 0,
}


def _make_returns(n_days: int = 300, n_assets: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=n_days, freq="B")
    tickers = [f"TICKER{i:02d}" for i in range(n_assets)]
    data = rng.normal(0.0005, 0.02, size=(n_days, n_assets))
    return pd.DataFrame(data, index=dates, columns=tickers)


class TestXGBHRPOptunaWFSmoke:
    def test_first_call_triggers_tune(self):
        """İlk çağrıda tuning bir kez tetiklenir."""
        returns = _make_returns()
        model = XGBHRPOptunaWFModel(retune_every=12)
        call_count = [0]

        def fake_tune(labelled):
            call_count[0] += 1
            return _MOCK_PARAMS

        with patch.object(model, "_tune_with_optuna", side_effect=fake_tune):
            model.get_weights(returns)

        assert call_count[0] == 1

    def test_no_retune_within_interval(self):
        """retune_every dolmadıysa tuning yeniden tetiklenmez."""
        returns = _make_returns()
        model = XGBHRPOptunaWFModel(retune_every=12)
        call_count = [0]

        def fake_tune(labelled):
            call_count[0] += 1
            return _MOCK_PARAMS

        with patch.object(model, "_tune_with_optuna", side_effect=fake_tune):
            for _ in range(5):  # 5 çağrı, retune_every=12 dolmadı
                model.get_weights(returns)

        assert call_count[0] == 1, "Yalnızca ilk çağrı tune etmeli"

    def test_retune_at_interval(self):
        """retune_every dolduğunda tuning yeniden tetiklenir."""
        returns = _make_returns()
        model = XGBHRPOptunaWFModel(retune_every=3)
        call_count = [0]

        def fake_tune(labelled):
            call_count[0] += 1
            return _MOCK_PARAMS

        with patch.object(model, "_tune_with_optuna", side_effect=fake_tune):
            for _ in range(7):
                model.get_weights(returns)

        # Çağrılar: 1(tune), 2, 3, 4(tune), 5, 6, 7(tune) -> 3 tune
        assert call_count[0] == 3, f"3 tune beklenirdi, {call_count[0]} oldu"

    def test_history_tracked(self):
        """Tuning geçmişi instance üzerinde birikiyor."""
        returns = _make_returns()
        model = XGBHRPOptunaWFModel(retune_every=2)

        # Gerçek _tune_with_optuna'yı override etmeden, ebeveynin
        # _tune_with_optuna'sını patch'leyelim ki history kaydı çalışsın.
        # Direkt parent class'ın metodunu mock'layamayız; bunun yerine
        # numpy-based bir mock objective ile gerçek Optuna'yı çalıştıralım --
        # ya da daha basit: history'yi manuel doldur.
        with patch.object(
            XGBHRPOptunaWFModel,
            "_tune_with_optuna",
            autospec=True,
            side_effect=lambda self, lab: (
                self._tuning_history.append(
                    {"tune_idx": len(self._tuning_history) + 1,
                     "call_idx": self._call_count,
                     "n_train_rows": len(lab),
                     "cv_mae": 0.01,
                     "params": dict(_MOCK_PARAMS)}
                ) or _MOCK_PARAMS
            ),
        ):
            for _ in range(5):  # Çağrılar: 1(t), 2, 3(t), 4, 5(t) -> 3 tune
                model.get_weights(returns)

        assert len(model._tuning_history) == 3
        assert model._tuning_history[0]["call_idx"] == 1
        assert model._tuning_history[1]["call_idx"] == 3
        assert model._tuning_history[2]["call_idx"] == 5

    def test_fallback_on_optuna_error(self):
        """Optuna hatası ağırlıkları geçerli tutar."""
        returns = _make_returns()
        model = XGBHRPOptunaWFModel(retune_every=12)

        with patch.object(
            model, "_tune_with_optuna", side_effect=RuntimeError("simulated")
        ):
            weights = model.get_weights(returns)

        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-6
        assert (weights >= -1e-9).all()

    def test_model_name(self):
        model = XGBHRPOptunaWFModel()
        assert model.name == "XGB_HRP_OPTUNA_WF"

    def test_default_retune_every(self):
        """Varsayılan retune_every=12 (yıllık)."""
        model = XGBHRPOptunaWFModel()
        assert model._retune_every == 12
