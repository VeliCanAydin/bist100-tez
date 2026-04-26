"""XGBHRPOptunaModel için smoke testler.

Optuna tuning mock'lanarak:
1. Ağırlıkların geçerli (sum≈1, negatif olmayan) olduğunu doğrular.
2. _tune_with_optuna'nın yalnızca bir kez çağrıldığını doğrular (caching).
3. Optuna hatası durumunda varsayılan parametrelere geri dönüldüğünü doğrular.
4. Yetersiz veriyle saf HRP'ye fallback çalıştığını doğrular.
"""

import logging
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.models.xgb_hrp_optuna import XGBHRPOptunaModel

# Optuna'nın bulabileceğine benzer gerçekçi parametreler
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


def _make_returns(
    n_days: int = 300,
    n_assets: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """XGBoost eğitimi için yeterli geçmişe sahip sentetik getiriler üretir."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=n_days, freq="B")
    tickers = [f"TICKER{i:02d}" for i in range(n_assets)]
    data = rng.normal(0.0005, 0.02, size=(n_days, n_assets))
    return pd.DataFrame(data, index=dates, columns=tickers)


class TestXGBHRPOptunaSmoke:
    def test_weights_valid(self):
        """Optuna mock ile ağırlıkların sum=1, all>=0 koşulunu sağladığını doğrular."""
        returns = _make_returns()
        model = XGBHRPOptunaModel()

        with patch.object(model, "_tune_with_optuna", return_value=_MOCK_PARAMS):
            weights = model.get_weights(returns)

        assert isinstance(weights, pd.Series), "Çıktı pd.Series olmalı"
        assert abs(weights.sum() - 1.0) < 1e-6, f"Ağırlıklar 1'e toplanmalı, mevcut: {weights.sum()}"
        assert (weights >= -1e-9).all(), "Tüm ağırlıklar negatif olmayan olmalı"
        assert set(weights.index) == set(returns.columns), "İndeks ticker'larla eşleşmeli"

    def test_tune_called_once(self):
        """Birden fazla get_weights() çağrısında tune'un yalnızca bir kez çalıştığını doğrular."""
        returns = _make_returns()
        model = XGBHRPOptunaModel()
        call_count = [0]

        def fake_tune(labelled):
            call_count[0] += 1
            return _MOCK_PARAMS

        with patch.object(model, "_tune_with_optuna", side_effect=fake_tune):
            model.get_weights(returns)
            model.get_weights(returns)
            model.get_weights(returns)

        assert call_count[0] == 1, (
            f"_tune_with_optuna yalnızca bir kez çağrılmalıydı, {call_count[0]} kez çağrıldı."
        )

    def test_fallback_to_defaults_on_optuna_error(self):
        """Optuna hatası durumunda modelin yine de geçerli ağırlıklar ürettiğini doğrular."""
        returns = _make_returns()
        model = XGBHRPOptunaModel()

        def raise_error(labelled):
            raise RuntimeError("Optuna simüle edilmiş hata")

        with patch.object(model, "_tune_with_optuna", side_effect=raise_error):
            weights = model.get_weights(returns)

        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-6
        assert (weights >= -1e-9).all()

    def test_fallback_to_hrp_on_insufficient_data(self):
        """Yetersiz veri durumunda saf HRP ağırlıklarına geri dönüldüğünü doğrular."""
        # 50 günlük veri özellik ısınması için yetersiz
        returns = _make_returns(n_days=50, n_assets=5)
        model = XGBHRPOptunaModel()

        with patch.object(model, "_tune_with_optuna", return_value=_MOCK_PARAMS) as mock_tune:
            weights = model.get_weights(returns)
            # Veri yetersiz olduğu için tune hiç çağrılmamalı
            mock_tune.assert_not_called()

        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-6

    def test_model_name(self):
        """Model adının doğru ayarlandığını doğrular."""
        model = XGBHRPOptunaModel()
        assert model.name == "XGB_HRP_OPTUNA"

    def test_inherits_from_xgb_hrp(self):
        """XGBHRPOptunaModel'in XGBHRPModel'den miras aldığını doğrular."""
        from src.models.xgb_hrp import XGBHRPModel

        model = XGBHRPOptunaModel()
        assert isinstance(model, XGBHRPModel)
