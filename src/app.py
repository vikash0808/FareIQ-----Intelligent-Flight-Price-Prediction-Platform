import os
from pathlib import Path
import sys

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import AIRLINES, CITIES, CLASSES, STOPS, TIME_WINDOWS  # noqa: E402

API_BASE_URL = os.getenv("FAREIQ_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="FareIQ — Flight Intelligence Platform", page_icon="✈️", layout="wide")


@st.cache_data
def load_data():
    data_path = PROJECT_ROOT / "data" / "Clean_Dataset.csv"
    if not data_path.exists():
        return None
    return pd.read_csv(data_path)


df = load_data()

st.sidebar.title("✈️ Airfare Control Center")
app_mode = st.sidebar.radio("Navigate:", ["🔮 Live ML Price Predictor", "📊 Historical Market Trends"])

# ── MODULE 1: PREDICTOR ──────────────────────────────────────────────
if app_mode == "🔮 Live ML Price Predictor":
    st.title("🔮 Airfare Forecasting Engine")
    st.caption(f"Dispatches to FastAPI + XGBoost microservice (`{API_BASE_URL}/predict`) for real-time inference.")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        source_city = st.selectbox("🛫 Source City", CITIES, index=0)
        departure_time = st.selectbox("⏰ Departure Window", TIME_WINDOWS, index=1)
        stops = st.selectbox("🛑 Stops", STOPS, index=0)
        class_type = st.selectbox("💺 Cabin Class", CLASSES, index=0)
    with col2:
        destination_city = st.selectbox("🛬 Destination City", CITIES, index=1)
        arrival_time = st.selectbox("🛬 Arrival Window", TIME_WINDOWS, index=2)
        airline = st.selectbox("✈️ Airline", AIRLINES, index=4)
        days_left = st.number_input("📅 Days Until Departure", min_value=1, max_value=50, value=10, step=1)

    duration = st.slider("⏱️ Flight Duration (Hours)", min_value=0.5, max_value=50.0, value=2.5, step=0.5)
    st.markdown("---")

    if st.button("🔮 Forecast Ticket Price", use_container_width=True):
        if source_city == destination_city:
            st.error("❌ Source and destination cannot be the same.")
        else:
            payload = {
                "airline": airline,
                "source_city": source_city,
                "departure_time": departure_time,
                "stops": stops,
                "arrival_time": arrival_time,
                "destination_city": destination_city,
                "class_type": class_type,
                "duration": float(duration),
                "days_left": int(days_left),
            }
            try:
                with st.spinner("Running inference..."):
                    response = requests.post(
                        f"{API_BASE_URL}/predict",
                        json=payload,
                        timeout=15,
                    )

                if response.status_code == 200:
                    price = float(response.json()["predicted_price"])
                    st.balloons()
                    st.success(f"### 💸 Estimated Fare: ₹{price:,.2f}")
                    st.caption("Prediction based on historical pricing patterns via XGBoost.")
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"❌ API Error ({response.status_code}): {detail}")
            except requests.exceptions.Timeout:
                st.error("❌ Prediction request timed out. Please try again.")
            except requests.exceptions.ConnectionError:
                st.error(
                    f"❌ Cannot reach API at {API_BASE_URL}. "
                    "Start it first with: `uvicorn src.main:app --reload`"
                )

# ── MODULE 2: ANALYTICS ──────────────────────────────────────────────
elif app_mode == "📊 Historical Market Trends":
    st.title("📊 Dataset Analysis & Visualizations")
    st.markdown("---")

    if df is None:
        st.warning("⚠️ `data/Clean_Dataset.csv` not found.")
    else:
        tab1, tab2 = st.tabs(["✈️ Airline Pricing", "📉 Booking Window"])

        with tab1:
            st.subheader("Average Fare by Airline")
            airline_counts = df.groupby("airline")["price"].mean().sort_values()
            st.bar_chart(airline_counts)

        with tab2:
            st.subheader("Price vs Days Left to Departure")
            trend = df.groupby("days_left")["price"].mean()
            st.line_chart(trend)

        st.markdown("---")
        st.subheader("📋 Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Avg Fare (INR)", f"₹{df['price'].mean():,.0f}")
        c3.metric("Routes", df.groupby(["source_city", "destination_city"]).ngroups)
