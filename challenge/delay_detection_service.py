import pandas as pd

from challenge.constants import DATAPATH
from challenge.model import DelayModel


def predict_delay(data: list) -> list[int]:
    model = DelayModel()
    model.load_model()
    df = pd.DataFrame(data)
    features = model.preprocess(data=df)
    predictions = model.predict(features)
    return predictions


def train_and_save_model(datapath: str = DATAPATH):
    data = pd.read_csv(filepath_or_buffer=datapath)
    model = DelayModel()
    features, target = model.preprocess(data=data, target_column="delay")
    model.fit(features=features, target=target)
    model.save_model()
