from pathlib import Path
import tempfile
import unittest

from src.inference import (
    build_feature_row,
    predict_fare_value,
    prepare_features,
    resolve_artifact_path,
)


class DummyModel:
    def __init__(self, value=5432.126):
        self.value = value
        self.last_input = None

    def predict(self, features):
        self.last_input = features
        return [self.value]


SAMPLE_FEATURES = [
    "duration",
    "days_left",
    "airline_Indigo",
    "airline_Vistara",
    "source_city_Delhi",
    "destination_city_Mumbai",
    "departure_time_Morning",
    "arrival_time_Afternoon",
    "stops_zero",
    "class_Economy",
]

SAMPLE_PAYLOAD = {
    "airline": "Indigo",
    "source_city": "Delhi",
    "departure_time": "Morning",
    "stops": "zero",
    "arrival_time": "Afternoon",
    "destination_city": "Mumbai",
    "class_type": "Economy",
    "duration": 2.5,
    "days_left": 10,
}


class InferenceUnitTests(unittest.TestCase):
    def test_build_feature_row_aligns_columns_and_values(self):
        row = build_feature_row(SAMPLE_PAYLOAD, SAMPLE_FEATURES)
        self.assertEqual(list(row.keys()), SAMPLE_FEATURES)
        self.assertEqual(row["duration"], 2.5)
        self.assertEqual(row["days_left"], 10.0)
        self.assertEqual(row["airline_Indigo"], 1.0)
        self.assertEqual(row["airline_Vistara"], 0.0)
        self.assertEqual(row["source_city_Delhi"], 1.0)
        self.assertEqual(row["destination_city_Mumbai"], 1.0)

    def test_predict_fare_value_returns_rounded_float(self):
        model = DummyModel(5432.126)
        price = predict_fare_value(SAMPLE_PAYLOAD, model, SAMPLE_FEATURES)
        self.assertEqual(price, 5432.13)
        self.assertIsNotNone(model.last_input)

    def test_predict_fare_clamps_negative_predictions(self):
        price = predict_fare_value(SAMPLE_PAYLOAD, DummyModel(-120.5), SAMPLE_FEATURES)
        self.assertEqual(price, 0.0)

    def test_predict_fare_rejects_same_source_and_destination(self):
        bad = dict(SAMPLE_PAYLOAD, destination_city="Delhi")
        with self.assertRaises(ValueError):
            predict_fare_value(bad, DummyModel(), SAMPLE_FEATURES)

    def test_predict_fare_rejects_non_positive_duration(self):
        bad = dict(SAMPLE_PAYLOAD, duration=0)
        with self.assertRaises(ValueError):
            predict_fare_value(bad, DummyModel(), SAMPLE_FEATURES)

    def test_predict_fare_rejects_invalid_days_left(self):
        bad = dict(SAMPLE_PAYLOAD, days_left=0)
        with self.assertRaises(ValueError):
            predict_fare_value(bad, DummyModel(), SAMPLE_FEATURES)

    def test_resolve_artifact_path_prefers_artifacts_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "artifacts").mkdir()
            preferred = root / "artifacts" / "flight_model.pkl"
            fallback = root / "flight_model.pkl"
            preferred.write_bytes(b"a")
            fallback.write_bytes(b"b")
            self.assertEqual(resolve_artifact_path("flight_model.pkl", base_dir=root), preferred)

            preferred.unlink()
            self.assertEqual(resolve_artifact_path("flight_model.pkl", base_dir=root), fallback)

    def test_prepare_features_returns_expected_shape(self):
        features = prepare_features(SAMPLE_PAYLOAD, SAMPLE_FEATURES)
        self.assertEqual(len(features), 1)


if __name__ == "__main__":
    unittest.main()
