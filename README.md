# Federated Energy Prediction ⚡
**Centralized vs Federated Learning for Household Energy Forecasting (with Streamlit Dashboard)**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://federatedenergyprediction.streamlit.app/)

**Live demo:** https://federatedenergyprediction.streamlit.app/

A complete end-to-end project that compares **centralized training** vs **federated learning (FedAvg)** for household energy forecasting, then ships the results in an interactive **Streamlit dashboard**.

---

## Why this matters
Household energy data can reveal personal routines and is sensitive under GDPR-style privacy expectations. Federated Learning (FL) enables training across multiple households while keeping **raw client data local**, sharing only model updates.

---

## What you can do in the app
- Upload a household CSV and run **next-step energy forecasting**.
- Auto-select **Central** or **Federated** model (lowest last-horizon MAE).
- Explore experiment results (clients/rounds/IID vs non-IID) with interactive charts.
- Visualize **data distribution across clients** (non-IID effects).
- View a **Centralized vs Federated** summary comparison figure.

---

## Live demo
- https://federatedenergyprediction.streamlit.app/

---

## Data & columns
Your dataset follows this mapping (used throughout training/analysis):

- `Aggregate` — total household power consumption
- `Appliance1` — Fridge
- `Appliance2` — Chest Freezer
- `Appliance3` — Upright Freezer
- `Appliance4` — Tumble Dryer
- `Appliance5` — Washing Machine
- `Appliance6` — Dishwasher
- `Appliance7` — Computer Site
- `Appliance8` — Television Site
- `Appliance9` — Electric Heater

### Input CSV format (Streamlit Forecast tab)
Upload a CSV containing:
- `Time`
- `Aggregate`
- `Appliance1` … `Appliance9`

The app:
- resamples to **15-minute intervals**,
- builds sequences of length **96** (24 hours at 15-min resolution),
- predicts the **next 4 steps**.

---

## Project structure
```bash
.
├── app.py
├── requirements.txt
├── assets/
│   ├── logo.png
│   └── styles.css
├── central_outputs/
│   └── central_model_portable.keras
├── fed_outputs/
│   └── federated_global_model_portable.keras
├── scalers/
│   ├── central_agg_scaler.joblib
│   ├── central_app_scaler.joblib
│   ├── fed_agg_scaler.joblib
│   └── fed_app_scaler.joblib
├── outputs/
│   └── new_experiment_results.csv
├── dashboard/assets/
│   └── central_vs_fed_metrics.png
└── data/
    └── CLEAN_House*.csv
```

---

## Run locally
### 1) Install
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### 2) Start the dashboard
```bash
streamlit run app.py
```

---

## Deploy (Streamlit Community Cloud)
1. Push this repository to GitHub.
2. Create a new Streamlit Cloud app.
3. Select repo + branch.
4. Set entry point: `app.py`.
5. Deploy.

**Important:** keep the deployment `requirements.txt` inference-only. If you train with Flower/Ray locally, use a separate `requirements-train.txt`.

---

## Federated Learning setup (high level)
- Framework: **Flower (flwr)**
- Strategy: **FedAvg** aggregation
- Clients: each household = one client (non-IID), optional IID simulation by pooling/shuffling.

---

## Privacy note (what FL does / does not do)
**FL does:** keeps raw client data local; aggregates model updates into a global model.

**FL does not:** automatically guarantee full privacy against inference attacks (without Secure Aggregation / Differential Privacy) or replace GDPR governance (consent, retention, access control, auditing).

---

## Tech stack
- Python, NumPy, Pandas
- TensorFlow / Keras
- scikit-learn + joblib
- Plotly
- Streamlit
- flwr[simulation]

---

