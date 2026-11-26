# ✈️ FareIQ — Intelligent Flight Price Prediction Platform

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28?style=for-the-badge)
![Optuna](https://img.shields.io/badge/Optuna-1C75BC?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)

**FareIQ** is an end-to-end machine learning platform that predicts Indian domestic flight fares using an Optuna-tuned **XGBoost** model trained on **300,000+ historical flight records**. It pairs a low-latency **FastAPI** inference microservice with a **Streamlit** analytics & forecasting dashboard and a standalone **Gradio** web interface for cloud deployment.

---

## 🚀 Key Features

- **High-Accuracy Predictions:** Achieved an **R² score of 97.35%** with a **Mean Absolute Error (MAE) of ₹2,084** on the test set.
- **Large-Scale Training Data:** Trained on **300,000+ Indian domestic flight records** across major airlines and metro routes (`Delhi`, `Mumbai`, `Bangalore`, `Kolkata`, `Hyderabad`, `Chennai`).
- **Hyperparameter Optimization:** Tuned with **Optuna**, outperforming a Random Forest baseline by **+1.13 percentage points in R²** and reducing MAE by **₹363**.
- **Low-Latency Inference API:** Loads serialized model and feature-alignment artifacts into RAM on FastAPI startup (`POST /predict`, `GET /`).
- **Dual Interactive Interfaces:**
  - **Streamlit App (`src/app.py`):** Live ML Price Predictor connected to FastAPI + Historical Market Trends analytics dashboard.
  - **Gradio App (`app.py`):** Self-contained UI ready for Hugging Face Spaces deployment.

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
     One-Hot Feature Alignment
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
├── app.py                # Standalone Gradio interface (Hugging Face Spaces)
├── requirements.txt      # Core Python dependencies
├── artifacts/            # Serialized model (flight_model.pkl) & feature columns
├── data/                 # Flight dataset (Clean_Dataset.csv)
├── src/
│   ├── train.py          # Model training & Optuna optimization pipeline
│   ├── main.py           # FastAPI inference service (/predict & health check)
│   ├── app.py            # Streamlit forecasting & market analytics dashboard
│   └── scraper.py        # Flight data scraping utility
└── README.md
```

---

## 💻 Getting Started

### Prerequisites
- Python 3.10+
- `pip` and `git`

### 1. Clone the Repository
```bash
git clone https://github.com/vikash0808/FareIQ-----Intelligent-Flight-Price-Prediction-Platform.git
cd FareIQ-----Intelligent-Flight-Price-Prediction-Platform
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the FastAPI Backend
From the project root:
```bash
uvicorn src.main:app --reload
```
Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit Dashboard
In a second terminal (with the FastAPI server running):
```bash
streamlit run src/app.py
```

### 5. (Optional) Run the Standalone Gradio App
```bash
pip install gradio
python app.py
```

---

## 🔬 Future Improvements

- Integrate real-time flight fare APIs for live pricing updates.
- Add prediction confidence intervals to communicate fare uncertainty.
- Automate periodic model retraining and drift monitoring.
- Containerize the API and UI services with Docker Compose.

---

## 👨‍💻 Author

**Vikash Dhillan** — B.Tech Computer Science  
GitHub: [@vikash0808](https://github.com/vikash0808)
