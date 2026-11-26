"""Shared artifact loading, feature alignment, and fare prediction utilities."""

from pathlib import Path
import pickle
from typing import Any, Dict, List, Tuple

try:
    import pandas as pd
except ImportError:  # pragma: no cover - allows running lightweight unit tests without pandas
    pd = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
TIME_WINDOWS = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOPS = ["zero", "one", "two_or_more"]
CLASSES = ["Economy", "Business"]
AIRLINES = ["SpiceJet", "AirAsia", "Vistara", "GO_FIRST", "Indigo", "Air_India"]

CATEGORICAL_COLS = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
]


def resolve_artifact_path(filename: str, base_dir: Path = PROJECT_ROOT) -> Path:
    """Locate a model artifact under artifacts/ first, falling back to project root."""
    candidates = [
        base_dir / "artifacts" / filename,
        base_dir / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}' in {[str(p) for p in candidates]}. "
        "Run 'python src/train.py' first to generate model artifacts."
    )


def load_artifacts(base_dir: Path = PROJECT_ROOT) -> Tuple[Any, List[str]]:
    """Load the serialized ML model and ordered feature column list."""
    model_path = resolve_artifact_path("flight_model.pkl", base_dir=base_dir)
    features_path = resolve_artifact_path("feature_columns.pkl", base_dir=base_dir)

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(features_path, "rb") as f:
        feature_columns = pickle.load(f)

    return model, list(feature_columns)


def build_feature_row(payload: Dict[str, Any], feature_columns: List[str]) -> Dict[str, float]:
    """Build an ordered one-hot feature dictionary matching the trained model columns."""
    row: Dict[str, float] = {col: 0.0 for col in feature_columns}

    if "duration" in row:
        row["duration"] = float(payload["duration"])
    if "days_left" in row:
        row["days_left"] = float(int(payload["days_left"]))

    raw_cats = {
        "airline": payload["airline"],
        "source_city": payload["source_city"],
        "departure_time": payload["departure_time"],
        "stops": payload["stops"],
        "arrival_time": payload["arrival_time"],
        "destination_city": payload["destination_city"],
        "class": payload.get("class_type", payload.get("class")),
    }

    for col_name, value in raw_cats.items():
        encoded_col = f"{col_name}_{value}"
        if encoded_col in row:
            row[encoded_col] = 1.0

    return row


def prepare_features(payload: Dict[str, Any], feature_columns: List[str]) -> Any:
    """Return a single-row DataFrame aligned strictly to the trained feature columns."""
    row = build_feature_row(payload, feature_columns)
    if pd is not None:
        return pd.DataFrame([row], columns=feature_columns)
    return [[row[col] for col in feature_columns]]


def predict_fare_value(
    payload: Dict[str, Any],
    model: Any,
    feature_columns: List[str],
) -> float:
    """Validate flight input and return a rounded predicted fare in INR."""
    if payload["source_city"] == payload["destination_city"]:
        raise ValueError("Source and destination cities cannot be the same.")
    if float(payload["duration"]) <= 0:
        raise ValueError("Flight duration must be greater than 0 hours.")
    if int(payload["days_left"]) < 1:
        raise ValueError("Days until departure must be at least 1.")

    features = prepare_features(payload, feature_columns)
    predicted_price = float(model.predict(features)[0])
    return round(max(predicted_price, 0.0), 2)
