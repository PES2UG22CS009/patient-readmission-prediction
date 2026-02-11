from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("model/model.pkl")


class ModelNotFoundError(RuntimeError):
    pass


def load_model():
    if not MODEL_PATH.exists():
        raise ModelNotFoundError(
            "Model file not found at model/model.pkl. Train first: python model/train.py"
        )
    return joblib.load(MODEL_PATH)


def predict_readmission(pipeline, features: dict) -> tuple[int, float]:
    # Convert dict -> DataFrame with 1 row, columns must match training columns
    X = pd.DataFrame([features])

    proba = pipeline.predict_proba(X)
    proba_1 = float(proba[0][1])  # compatible with list or numpy array

    pred = 1 if proba_1 >= 0.5 else 0
    return pred, proba_1
