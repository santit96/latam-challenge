import pandas as pd

from challenge.constants import DATAPATH
from challenge.model import DelayModel


def predict_delay(model: DelayModel, data: list) -> list[int]:
    """Predict delays for flights using the provided model.

    Args:
        model: DelayModel instance
        data: List of flight data dictionaries

    Returns:
        List of predictions (0 or 1)
    """
    df = pd.DataFrame(data)
    features = model.preprocess(data=df)
    predictions = model.predict(features)
    return predictions


def train_and_save_model(datapath: str = DATAPATH):
    """Train a new delay prediction model and save it to disk.
    Args:
        datapath: Path to the CSV file containing training data.
                 Defaults to DATAPATH from constants.
    Returns:
        None. The trained model is saved to disk.
    """
    data = pd.read_csv(filepath_or_buffer=datapath)
    model = DelayModel()
    features, target = model.preprocess(data=data, target_column="delay")
    model.fit(features=features, target=target)
    model.save_model()
