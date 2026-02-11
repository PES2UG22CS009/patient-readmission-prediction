import numpy as np
import pandas as pd

from app.predictor import predict_readmission


def test_predict_readmission_thresholding():
    class DummyPipeline:
        def predict_proba(self, X):
            # prob(class1)=0.49 -> label should be 0
            return np.array([[0.51, 0.49]])

    pred, prob = predict_readmission(DummyPipeline(), {"age": 40})
    assert pred == 0
    assert abs(prob - 0.49) < 1e-9


def test_predict_readmission_dataframe_shape():
    # Ensures dict -> DataFrame conversion works
    class DummyPipeline:
        def predict_proba(self, X):
            assert isinstance(X, pd.DataFrame)
            assert len(X) == 1
            return np.array([[0.1, 0.9]])

    pred, prob = predict_readmission(DummyPipeline(), {"age": 70, "foo": "bar"})
    assert pred == 1
    assert 0.0 <= prob <= 1.0
