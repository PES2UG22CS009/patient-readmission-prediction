from fastapi import FastAPI, HTTPException
from app.schema import PredictRequest, PredictionResponse
from app.predictor import load_model, predict_readmission, ModelNotFoundError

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
        raise HTTPException(status_code=500, detail=str(e))

    pred, prob = predict_readmission(_model, payload.features)
    return PredictionResponse(readmission_prediction=pred, risk_probability=prob)
