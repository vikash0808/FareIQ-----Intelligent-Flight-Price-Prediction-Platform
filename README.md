# ✈️ FareIQ — Intelligent Flight Price Prediction Platform

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28?style=for-the-badge)
![Optuna](https://img.shields.io/badge/Optuna-1C75BC?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)

**FareIQ** is an end-to-end machine learning platform that predicts Indian domestic flight fares using an Optuna-tuned **XGBoost** model trained on **300,000+ historical flight records**. It pairs a low-latency **FastAPI** inference microservice (powered by a shared inference engine) with a **Streamlit** analytics & forecasting dashboard and a standalone **Gradio** web interface.

---

## 🚀 Key Features

- **High-Accuracy Predictions:** Achieved an **R² score of 97.35%** with a **Mean Absolute Error (MAE) of ₹2,084** on the test set.
- **Large-Scale Training Data:** Trained on **300,000+ Indian domestic flight records** across major airlines and metro routes (`Delhi`, `Mumbai`, `Bangalore`, `Kolkata`, `Hyderabad`, `Chennai`).
- **Hyperparameter Optimization:** Tuned with **Optuna**, outperforming a Random Forest baseline by **+1.13 percentage points in R²** and reducing MAE by **₹363**.
- **Shared Inference Engine (`src/inference.py`):** Single source of truth for artifact discovery (`artifacts/` with root fallback), ordered one-hot feature alignment, and input validation used by both FastAPI and Gradio.
- **Modern FastAPI Service (`src/main.py`):** Uses FastAPI `lifespan` startup loading, strict Pydantic validation (`duration > 0`, `days_left >= 1`, distinct source/destination), and exposes `GET /`, `GET /health`, `GET /metadata`, and `POST /predict`.
- **Dual Interactive Interfaces:**
  - **Streamlit Dashboard (`src/app.py`):** Live ML Price Predictor (configurable via `FAREIQ_API_URL`) + Historical Market Trends charts.
  - **Gradio App (`app.py`):** Self-contained UI ready for Hugging Face Spaces deployment.
- **Automated Unit Tests (`tests/test_inference.py`):** Verifies feature alignment, input validation, negative-price clamping, and artifact resolution.

---

## 📊 Model Performance

| Metric | Result |
| :--- | ---: |
| Training Dataset | 300,000+ records |
| R² Score | **97.35%** |
| Mean Absolute Error (MAE) | **₹2,084** |
| Inference Latency | **< 100 ms** |
| Baseline Comparison | Outperformed Random Forest (+1.13% R², −₹363 MAE) |

---

## 🏗️ System Architecture

```text
                User
         ┌───────┴───────┐
         ▼               ▼
   Streamlit UI      Gradio UI
   (src/app.py)      (app.py)
         │               │
         ▼               │
   FastAPI Backend       │
   (src/main.py)         │
         │               │
         └───────┬───────┘
                 ▼
     Shared Inference Engine
       (src/inference.py)
                 │
                 ▼
      Trained XGBoost Model
  (artifacts/flight_model.pkl)
                 │
                 ▼
       Predicted Flight Fare
```

---

## 📁 Project Structure

```text
FareIQ-----Intelligent-Flight-Price-Prediction-Platform/
├── app.py                   # Standalone Gradio interface (Hugging Face Spaces)
├── requirements.txt         # Full Python dependencies (ML, FastAPI, Streamlit, Gradio)
├── artifacts/               # Serialized model (flight_model.pkl) & feature columns
├── data/                    # Flight dataset (Clean_Dataset.csv)
├── src/
│   ├── __init__.py
│   ├── inference.py         # Shared artifact loader, feature alignment & prediction
│   ├── main.py              # FastAPI service (/health, /metadata, /predict)
│   ├── app.py               # Streamlit forecasting & market analytics dashboard
│   ├── train.py             # Model training & Optuna optimization pipeline
│   └── scraper.py           # Playwright live flight price scraper
├── tests/
│   └── test_inference.py    # Unit tests for feature alignment, validation & artifacts
├── .gitignore
└── README.md
```

---

## 💻 Getting Started

### Prerequisites
- Python 3.10+
- `pip` and `git`

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/vikash0808/FareIQ-----Intelligent-Flight-Price-Prediction-Platform.git
cd FareIQ-----Intelligent-Flight-Price-Prediction-Platform

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the FastAPI Backend
```bash
uvicorn src.main:app --reload
```
Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Run the Streamlit Dashboard
In a second terminal (with FastAPI running; optionally set `FAREIQ_API_URL` if hosted remotely):
```bash
streamlit run src/app.py
```

### 4. (Optional) Run the Standalone Gradio App
```bash
python app.py
```

### 5. Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` or `/health` | `GET` | Service health check and artifact load status |
| `/metadata` | `GET` | Supported airlines, cities, time windows, stops, and cabin classes |
| `/predict` | `POST` | Validates flight input and returns `{"status": "success", "predicted_price": ...}` |

---

## 👨‍💻 Author

**Vikash Dhillan** — B.Tech Computer Science  
GitHub: [@vikash0808](https://github.com/vikash0808)
