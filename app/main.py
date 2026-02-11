from fastapi import FastAPI, HTTPException

from app.predictor import ModelNotFoundError, load_model, predict_readmission
from app.schema import PredictionResponse, PredictRequest

app = FastAPI(title="Patient Readmission Prediction API", version="1.0.0")

_model = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictRequest):
    global _model
    try:
        if _model is None:
            _model = load_model()
    except ModelNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    pred, prob = predict_readmission(_model, payload.features)
    return PredictionResponse(readmission_prediction=pred, risk_probability=prob)
