from typing import Any, Dict

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(
        ...,
        description="Key-value map of all input features. Keys must match training columns.",
    )


class PredictionResponse(BaseModel):
    readmission_prediction: int = Field(..., description="0 = No, 1 = Yes")
    risk_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of readmission"
    )
