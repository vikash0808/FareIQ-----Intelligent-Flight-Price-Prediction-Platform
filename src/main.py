from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.inference import (
    AIRLINES,
    CITIES,
    CLASSES,
    STOPS,
    TIME_WINDOWS,
    load_artifacts,
    predict_fare_value,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.feature_columns = None
    try:
        model, feature_columns = load_artifacts()
        app.state.model = model
        app.state.feature_columns = feature_columns
        logger.info("Model artifacts loaded into memory (%d features).", len(feature_columns))
    except FileNotFoundError as exc:
        logger.warning("Startup without model artifacts: %s", exc)
    yield


app = FastAPI(
    title="FareIQ — Flight Price Prediction API",
    version="1.1.0",
    lifespan=lifespan,
)


class FlightInput(BaseModel):
    airline: str
    source_city: str
    departure_time: str
    stops: str
    arrival_time: str
    destination_city: str
    class_type: str = Field(..., description="Economy or Business")
    duration: float = Field(..., gt=0, le=60, description="Flight duration in hours")
    days_left: int = Field(..., ge=1, le=365, description="Days until departure")

    @model_validator(mode="after")
    def validate_distinct_cities(self):
        if self.source_city == self.destination_city:
            raise ValueError("source_city and destination_city cannot be the same.")
        return self


@app.get("/")
@app.get("/health")
def health_check():
    model_loaded = (
        getattr(app.state, "model", None) is not None
        and getattr(app.state, "feature_columns", None) is not None
    )
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "message": "FareIQ API backend is responding normally.",
    }


@app.get("/metadata")
def get_metadata():
    return {
        "airlines": AIRLINES,
        "cities": CITIES,
        "time_windows": TIME_WINDOWS,
        "stops": STOPS,
        "classes": CLASSES,
    }


@app.post("/predict")
def predict_fare(data: FlightInput):
    model = getattr(app.state, "model", None)
    feature_columns = getattr(app.state, "feature_columns", None)

    if model is None or feature_columns is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Run 'python src/train.py' first.",
        )

    try:
        predicted_price = predict_fare_value(data.model_dump(), model, feature_columns)
        return {
            "status": "success",
            "predicted_price": predicted_price,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
