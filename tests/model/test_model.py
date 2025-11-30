import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from challenge.model import DelayModel


class TestModel(unittest.TestCase):
    FEATURES_COLS = [
        "OPERA_Latin American Wings",
        "MES_7",
        "MES_10",
        "OPERA_Grupo LATAM",
        "MES_12",
        "TIPOVUELO_I",
        "MES_4",
        "MES_11",
        "OPERA_Sky Airline",
        "OPERA_Copa Air",
    ]

    TARGET_COL = ["delay"]

    def setUp(self) -> None:
        super().setUp()
        self.model = DelayModel()
        data_path = Path(__file__).parent.parent.parent / "data" / "data.csv"
        self.data = pd.read_csv(filepath_or_buffer=data_path)

    def _preprocess_and_fit(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        features, target = self.model.preprocess(data=self.data, target_column="delay")
        self.model.fit(features=features, target=target)
        return features, target

    def test_model_preprocess_for_training(self):
        features, target = self.model.preprocess(data=self.data, target_column="delay")

        assert isinstance(features, pd.DataFrame)
        assert features.shape[1] == len(self.FEATURES_COLS)
        assert set(features.columns) == set(self.FEATURES_COLS)

        assert isinstance(target, pd.DataFrame)
        assert target.shape[1] == len(self.TARGET_COL)
        assert set(target.columns) == set(self.TARGET_COL)

    def test_model_preprocess_for_serving(self):
        features = self.model.preprocess(data=self.data)

        assert isinstance(features, pd.DataFrame)
        assert features.shape[1] == len(self.FEATURES_COLS)
        assert set(features.columns) == set(self.FEATURES_COLS)

    def test_model_fit(self):
        features, target = self._preprocess_and_fit()

        _, features_validation, _, target_validation = train_test_split(
            features, target, test_size=0.33, random_state=42
        )

        predicted_target = self.model._model.predict(features_validation)

        report = classification_report(target_validation, predicted_target, output_dict=True)

        assert report["0"]["recall"] < 0.60
        assert report["0"]["f1-score"] < 0.71
        assert report["1"]["recall"] > 0.60
        assert report["1"]["f1-score"] > 0.30

    def test_model_predict(self):
        features, _ = self._preprocess_and_fit()

        predicted_targets = self.model.predict(features=features)

        assert isinstance(predicted_targets, list)
        assert len(predicted_targets) == features.shape[0]
        assert all(isinstance(predicted_target, int) for predicted_target in predicted_targets)

    def test_save_model(self):
        """Test that model can be saved to disk"""
        self._preprocess_and_fit()
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_model.pkl")
            self.model.save_model(filepath=filepath)

            assert os.path.exists(filepath)
            assert os.path.getsize(filepath) > 0

    def test_load_model(self):
        """Test that model can be loaded from disk"""
        self._preprocess_and_fit()
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_model.pkl")
            self.model.save_model(filepath=filepath)

            new_model = DelayModel()
            new_model.load_model(filepath=filepath)

            assert new_model._model is not None
            test_features = self.model.preprocess(data=self.data)
            predictions = new_model.predict(features=test_features[:10])
            assert len(predictions) == 10

    def test_calculate_min_diff(self):
        """Test calculation of time difference in minutes"""
        test_row = pd.Series({"Fecha-O": "2023-01-01 10:30:00", "Fecha-I": "2023-01-01 10:00:00"})

        min_diff = self.model._calculate_min_diff(test_row)

        assert min_diff == 30.0

    def test_get_delay(self):
        """Test delay classification based on threshold"""
        test_data = pd.DataFrame({"min_diff": [10, 20, 15, 30, 5]})

        delays = self.model._get_delay(test_data, threshold_in_minutes=15)

        assert isinstance(delays, np.ndarray)
        assert len(delays) == 5
        assert list(delays) == [0, 1, 0, 1, 0]

    def test_create_cat_feature_dummies(self):
        """Test creation of categorical feature dummies"""
        test_data = pd.DataFrame({"OPERA": ["Grupo LATAM", "Sky Airline", "Copa Air"], "TIPOVUELO": ["I", "N", "I"]})

        dummies = self.model._create_cat_feature_dummies(test_data, ["OPERA", "TIPOVUELO"])

        assert isinstance(dummies, pd.DataFrame)
        assert dummies.shape[0] == 3
        assert "OPERA_Grupo LATAM" in dummies.columns
        assert "OPERA_Sky Airline" in dummies.columns
        assert "OPERA_Copa Air" in dummies.columns
        assert "TIPOVUELO_I" in dummies.columns
        assert "TIPOVUELO_N" in dummies.columns
