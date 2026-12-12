
"""Модели прогнозирования стоимости квартир."""

import os
from functools import lru_cache

import pandas as pd


FEATURES = (
    "rooms",
    "area",
    "floor",
    "total_floors",
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001",
)

MLFLOW_MODEL_NAME = "LinReg"
CHAMPION_ALIAS = "champion"


def baseline_const(X):
    return [10_000_000 for _ in X]


@lru_cache(maxsize=1)
def load_champion():
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = (
        f"models:/{MLFLOW_MODEL_NAME}@{CHAMPION_ALIAS}"
    )

    return mlflow.sklearn.load_model(model_uri)


def mlflow_champion(X):
    model = load_champion()

    df = pd.DataFrame(X, columns=FEATURES)

    df = df.astype({
        "rooms": "int64",
        "area": "float64",
        "floor": "int64",
        "total_floors": "int64",
    })

    return model.predict(df)


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": mlflow_champion,
    "mlflow_champion": mlflow_champion,
}


def predict(model_name, X):
    return MODELS[model_name](X)
