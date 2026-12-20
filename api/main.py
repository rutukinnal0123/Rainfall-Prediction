"""Simple FastAPI service for Rainfall Prediction."""

from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import RAW_FEATURE_COLUMNS
from src.predict import load_artifacts, predict_rainfall

app = FastAPI(
    title="Rainfall Prediction API",
    description="Simple Python FastAPI service predicting same-day rainfall using a pickled scikit-learn pipeline.",
    version="1.0.0",
)


class WeatherInput(BaseModel):
    pressure: float = Field(..., ge=850.0, le=1100.0)
    maxtemp: float = Field(..., ge=-50.0, le=60.0)
    temparature: float = Field(..., ge=-50.0, le=60.0)
    mintemp: float = Field(..., ge=-60.0, le=55.0)
    dewpoint: float = Field(..., ge=-60.0, le=50.0)
    humidity: float = Field(..., ge=0.0, le=100.0)
    cloud: float = Field(..., ge=0.0, le=100.0)
    sunshine: float = Field(..., ge=0.0, le=24.0)
    winddirection: float = Field(..., ge=0.0, le=360.0)
    windspeed: float = Field(..., ge=0.0, le=250.0)

    @model_validator(mode="after")
    def check_temperatures(self) -> "WeatherInput":
        if self.maxtemp < self.mintemp:
            raise ValueError("maxtemp cannot be lower than mintemp.")
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pressure": 1019.7,
                "maxtemp": 20.3,
                "temparature": 19.3,
                "mintemp": 18.0,
                "dewpoint": 18.4,
                "humidity": 95.0,
                "cloud": 91.0,
                "sunshine": 0.0,
                "winddirection": 40.0,
                "windspeed": 14.2,
            }
        }
    )


class ShapFactor(BaseModel):
    feature: str
    feature_value: float
    shap_impact: float
    direction: str


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_rain: float
    probability_no_rain: float
    threshold_used: float
    model_name: str
    top_factors: List[ShapFactor]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    required_features: List[str]


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        _, metadata, _ = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=metadata["best_model_name"],
        required_features=RAW_FEATURE_COLUMNS,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(payload: WeatherInput) -> PredictionResponse:
    try:
        return PredictionResponse(**predict_rainfall(payload.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
