import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from challenge.constants import CAT_COLUMNS, MODEL_PATH, TOP_10_FEATURES

logger = logging.getLogger(__name__)


class DelayModelError(Exception):
    """Custom exception for DelayModel errors."""

    pass


class DelayModel:
    def __init__(self):
        self._model = None  # Model should be saved in this attribute.

    def _calculate_min_diff(self, data: pd.DataFrame) -> float:
        """
        Calculate the difference in minutes between 'Fecha-O' and 'Fecha-I'.
        """
        fecha_o = datetime.strptime(data["Fecha-O"], "%Y-%m-%d %H:%M:%S")
        fecha_i = datetime.strptime(data["Fecha-I"], "%Y-%m-%d %H:%M:%S")
        min_diff = ((fecha_o - fecha_i).total_seconds()) / 60
        return min_diff

    def _get_delay(self, data: pd.DataFrame, threshold_in_minutes: int = 15) -> np.ndarray:
        """
        Get delay target based on threshold.
        """
        return np.where(data["min_diff"] > threshold_in_minutes, 1, 0)

    def _create_cat_feature_dummies(self, data: pd.DataFrame, cat_columns: list[str]) -> pd.DataFrame:
        dummies = [pd.get_dummies(data[column], prefix=column) for column in cat_columns]
        return pd.concat(
            dummies,
            axis=1,
        )

    def preprocess(
        self, data: pd.DataFrame, target_column: str = None
    ) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
        """
        Prepare raw data for training or predict.

        Args:
            data (pd.DataFrame): raw data.
            target_column (str, optional): if set, the target is returned.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: features and target.
            or
            pd.DataFrame: features.
        """
        features = self._create_cat_feature_dummies(data, CAT_COLUMNS)

        for feature in TOP_10_FEATURES:
            if feature not in features.columns:
                features[feature] = 0

        top_features = features[TOP_10_FEATURES]

        if target_column:
            data["min_diff"] = data.apply(self._calculate_min_diff, axis=1)
            data[target_column] = self._get_delay(data)
            return top_features, data[[target_column]]
        return top_features

    def fit(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """
        Fit model with preprocessed data.

        Args:
            features (pd.DataFrame): preprocessed data.
            target (pd.DataFrame): target.
        """
        target_series = target.iloc[:, 0] if isinstance(target, pd.DataFrame) else target
        x_train, x_test, y_train, y_test = train_test_split(
            features, target_series, test_size=0.33, random_state=42, stratify=target_series
        )
        n_y0 = len(y_train[y_train == 0])
        n_y1 = len(y_train[y_train == 1])
        self._model = LogisticRegression(class_weight={1: n_y0 / len(y_train), 0: n_y1 / len(y_train)})
        self._model.fit(x_train, y_train)
        reg_y_preds = self._model.predict(x_test)
        logger.info("Confusion Matrix: %s", confusion_matrix(y_test, reg_y_preds))
        logger.info("Classification Report:\n%s", classification_report(y_test, reg_y_preds))

    def predict(self, features: pd.DataFrame) -> list[int]:
        """
        Predict delays for new flights.

        Args:
            features (pd.DataFrame): preprocessed data.

        Returns:
            (List[int]): predicted targets.
        """
        if self._model is None:
            raise DelayModelError("Model has not been trained. Call fit() first or load a trained model.")

        predictions = self._model.predict(features)
        return predictions.tolist()

    def save_model(self, filepath: str = MODEL_PATH) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath (str): Path where the model will be saved. Defaults to MODEL_PATH.
        """
        if self._model is None:
            raise DelayModelError("No model to save. Train the model first using fit().")

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, filepath)
        logger.info("Model saved to %s", filepath)

    def load_model(self, filepath: str = MODEL_PATH) -> None:
        """
        Load a trained model from disk.

        Args:
            filepath (str): Path to the saved model file. Defaults to MODEL_PATH.
        """
        if not Path(filepath).exists():
            raise DelayModelError(f"Model file not found: {filepath}")

        self._model = joblib.load(filepath)
        logger.info("Model loaded from %s", filepath)
