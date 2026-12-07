"""Forecasts must depend only on the history at their own origin."""
import unittest
from unittest.mock import patch

import numpy as np

from src.models.arima_model import ARIMAForecaster


class ForecastOriginTest(unittest.TestCase):
    def test_every_origin_uses_its_own_history(self):
        model = ARIMAForecaster()
        model.sensor_indices = [0]
        model.fitted_params = {0: [1.0]}
        model.pred_len = 2
        windows = np.arange(600 * 3 * 2).reshape(600, 3, 2)
        with patch("src.models.arima_model.ARIMA") as arima:
            def forecast(history, **kwargs):
                fitted = arima.return_value.filter.return_value
                fitted.forecast.return_value = np.repeat(history[-1] + 1, 2)
                return arima.return_value

            arima.side_effect = forecast
            predictions = model.predict(windows)

        for step in range(2):
            np.testing.assert_equal(predictions[:, step, 0], windows[:, -1, 0] + 1)
            np.testing.assert_equal(predictions[:, step, 1], windows[:, -1, 1])
