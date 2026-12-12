"""FastAPI backend service for Rainfall Prediction."""

from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import RAW_FEATURE_COLUMNS
from src.predict import load_artifacts, predict_rainfall

app = FastAPI(
    title="Rainfall Prediction API",
    description=(
        "Intermediate ML inference service predicting same-day rainfall occurrence (yes/no) "
        "from daily meteorological observations using a saved scikit-learn pipeline and SHAP explanations. "
        "Note: Experimental ML system, not an official meteorological forecasting service."
    ),
    version="1.0.0",
)


class WeatherInput(BaseModel):
    """Validated daily weather parameters matching training schema."""

    pressure: float = Field(..., ge=850.0, le=1100.0, description="Atmospheric pressure (hPa)")
    maxtemp: float = Field(..., ge=-50.0, le=60.0, description="Maximum daily temperature (°C)")
    temparature: float = Field(
        ...,
        ge=-50.0,
        le=60.0,
        description="Observed/mean temperature (°C) — column spelling matches source CSV",
    )
    mintemp: float = Field(..., ge=-60.0, le=55.0, description="Minimum daily temperature (°C)")
    dewpoint: float = Field(..., ge=-60.0, le=50.0, description="Dew point temperature (°C)")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    cloud: float = Field(..., ge=0.0, le=100.0, description="Cloud cover (%)")
    sunshine: float = Field(..., ge=0.0, le=24.0, description="Bright sunshine duration (hours)")
    winddirection: float = Field(..., ge=0.0, le=360.0, description="Wind direction (degrees)")
    windspeed: float = Field(..., ge=0.0, le=250.0, description="Wind speed (km/h)")

    @model_validator(mode="after")
    def validate_temperature_order(self) -> "WeatherInput":
        if self.maxtemp < self.mintemp:
            raise ValueError(
                f"maxtemp ({self.maxtemp}) cannot be lower than mintemp ({self.mintemp})."
            )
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
    optimal_threshold: float
    required_features: List[str]
    version: str


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify API availability and confirm saved ML artifacts can be loaded."""
    try:
        _, metadata, _ = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model artifact load error: {exc}") from exc

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=metadata["best_model_name"],
        optimal_threshold=float(metadata.get("optimal_threshold", 0.5)),
        required_features=RAW_FEATURE_COLUMNS,
        version=app.version,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_endpoint(payload: WeatherInput) -> PredictionResponse:
    """Predict rainfall occurrence and return probabilities plus top SHAP drivers."""
    try:
        result = predict_rainfall(payload.model_dump())
        return PredictionResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
