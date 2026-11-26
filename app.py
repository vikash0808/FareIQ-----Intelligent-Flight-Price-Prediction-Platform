import gradio as gr

from src.inference import (
    AIRLINES,
    CITIES,
    CLASSES,
    STOPS,
    TIME_WINDOWS,
    load_artifacts,
    predict_fare_value,
)

model, feature_columns = load_artifacts()


def predict(
    airline,
    source_city,
    departure_time,
    stops,
    arrival_time,
    destination_city,
    class_type,
    duration,
    days_left,
):
    payload = {
        "airline": airline,
        "source_city": source_city,
        "departure_time": departure_time,
        "stops": stops,
        "arrival_time": arrival_time,
        "destination_city": destination_city,
        "class_type": class_type,
        "duration": duration,
        "days_left": days_left,
    }
    try:
        prediction = predict_fare_value(payload, model, feature_columns)
        return f"₹{prediction:,.2f}"
    except ValueError as exc:
        return str(exc)


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(AIRLINES, value="Indigo", label="✈️ Airline"),
        gr.Dropdown(CITIES, value="Delhi", label="🛫 Source City"),
        gr.Dropdown(TIME_WINDOWS, value="Morning", label="⏰ Departure Time"),
        gr.Dropdown(STOPS, value="zero", label="🛑 Stops"),
        gr.Dropdown(TIME_WINDOWS, value="Afternoon", label="🛬 Arrival Time"),
        gr.Dropdown(CITIES, value="Mumbai", label="🛬 Destination City"),
        gr.Dropdown(CLASSES, value="Economy", label="💺 Class"),
        gr.Slider(0.5, 50.0, value=2.5, step=0.5, label="⏱️ Duration (Hours)"),
        gr.Slider(1, 50, value=10, step=1, label="📅 Days Until Departure"),
    ],
    outputs=gr.Textbox(label="💸 Predicted Fare"),
    title="✈️ FareIQ — Flight Price Predictor",
    description="Optuna-tuned XGBoost model trained on 300,000+ Indian domestic flight records.",
)

if __name__ == "__main__":
    demo.launch()
