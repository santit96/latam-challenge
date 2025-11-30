import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from challenge import app


class TestBatchPipeline(unittest.TestCase):
    @patch("challenge.model.DelayModel.load_model")
    def setUp(self, mock_load):
        mock_load.return_value = None
        self.client = TestClient(app)
        self.client.__enter__()

    def test_should_get_predict(self):
        app.state.model._model = MagicMock()
        app.state.model._model.predict.return_value = np.array([0])

        data = {"flights": [{"OPERA": "Aerolineas Argentinas", "TIPOVUELO": "N", "MES": 3}]}
        response = self.client.post("/predict", json=data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"predict": [0]})

    def test_should_failed_unkown_column_1(self):
        data = {"flights": [{"OPERA": "Aerolineas Argentinas", "TIPOVUELO": "N", "MES": 13}]}
        response = self.client.post("/predict", json=data)
        self.assertEqual(response.status_code, 422)

    def test_should_failed_unkown_column_2(self):
        data = {"flights": [{"OPERA": "Aerolineas Argentinas", "TIPOVUELO": "O", "MES": 13}]}
        response = self.client.post("/predict", json=data)
        self.assertEqual(response.status_code, 422)

    def test_should_failed_unkown_column_3(self):
        data = {"flights": [{"OPERA": "Argentinas", "TIPOVUELO": "O", "MES": 13}]}
        response = self.client.post("/predict", json=data)
        self.assertEqual(response.status_code, 422)
