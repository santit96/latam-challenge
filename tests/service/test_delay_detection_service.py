import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from pandas.testing import assert_frame_equal

from challenge.delay_detection_service import predict_delay, train_and_save_model


class TestDelayDetectionService(unittest.TestCase):

    def setUp(self) -> None:
        self.sample_data_dict = [
            {
                "OPERA": "Grupo LATAM",
                "TIPOVUELO": "I",
                "MES": 7,
                "Fecha-I": "2023-01-01 10:00:00",
                "Fecha-O": "2023-01-01 10:20:00",
            },
            {
                "OPERA": "Sky Airline",
                "TIPOVUELO": "I",
                "MES": 10,
                "Fecha-I": "2023-02-01 14:00:00",
                "Fecha-O": "2023-02-01 14:45:00",
            },
            {
                "OPERA": "Copa Air",
                "TIPOVUELO": "N",
                "MES": 12,
                "Fecha-I": "2023-03-01 08:00:00",
                "Fecha-O": "2023-03-01 08:10:00",
            },
        ]
        self.sample_data = pd.DataFrame(self.sample_data_dict)

        self.sample_features = pd.DataFrame(
            {
                "OPERA_Latin American Wings": [0, 0, 0],
                "MES_7": [1, 0, 0],
                "MES_10": [0, 1, 0],
                "OPERA_Grupo LATAM": [1, 0, 0],
                "MES_12": [0, 0, 1],
                "TIPOVUELO_I": [1, 1, 0],
                "MES_4": [0, 0, 0],
                "MES_11": [0, 0, 0],
                "OPERA_Sky Airline": [0, 1, 0],
                "OPERA_Copa Air": [0, 0, 1],
            }
        )

    @patch("challenge.delay_detection_service.DelayModel")
    def test_predict_delay_calls_model_correctly(self, mock_model_class):
        """Test that predict_delay instantiates model and calls methods in correct order"""
        mock_model_instance = MagicMock()
        mock_model_class.return_value = mock_model_instance
        mock_model_instance.preprocess.return_value = self.sample_features
        mock_model_instance.predict.return_value = [0, 1, 0]

        result = predict_delay(self.sample_data_dict)

        mock_model_class.assert_called_once()
        mock_model_instance.load_model.assert_called_once()
        mock_model_instance.preprocess.assert_called_once()
        call_args = mock_model_instance.preprocess.call_args
        assert_frame_equal(call_args.kwargs["data"], self.sample_data)
        mock_model_instance.predict.assert_called_once_with(self.sample_features)
        assert result == [0, 1, 0]

    @patch("challenge.delay_detection_service.pd.read_csv")
    @patch("challenge.delay_detection_service.DelayModel")
    def test_train_and_save_model_with_default_path(self, mock_model_class, mock_read_csv):
        """Test that train_and_save_model uses default data path and calls methods correctly"""
        mock_read_csv.return_value = self.sample_data
        mock_model_instance = MagicMock()
        mock_model_class.return_value = mock_model_instance

        expected_features = self.sample_features
        expected_target = pd.Series([0, 1, 0])
        mock_model_instance.preprocess.return_value = (expected_features, expected_target)

        train_and_save_model()

        mock_read_csv.assert_called_once()
        mock_model_instance.preprocess.assert_called_once_with(data=self.sample_data, target_column="delay")
        mock_model_instance.fit.assert_called_once_with(features=expected_features, target=expected_target)
        mock_model_instance.save_model.assert_called_once()

    @patch("challenge.delay_detection_service.pd.read_csv")
    @patch("challenge.delay_detection_service.DelayModel")
    def test_train_and_save_model_with_custom_path(self, mock_model_class, mock_read_csv):
        """Test that train_and_save_model accepts custom data path"""
        custom_path = "/custom/path/to/data.csv"
        mock_read_csv.return_value = self.sample_data
        mock_model_instance = MagicMock()
        mock_model_class.return_value = mock_model_instance
        mock_model_instance.preprocess.return_value = (self.sample_features, pd.Series([0, 1, 0]))

        train_and_save_model(datapath=custom_path)

        mock_read_csv.assert_called_once_with(filepath_or_buffer=custom_path)


if __name__ == "__main__":
    unittest.main()
