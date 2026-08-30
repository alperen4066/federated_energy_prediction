# Federated Energy Prediction ⚡

**Privacy-aware household energy forecasting with Centralized Learning, Federated Learning, Flower, GRU models, Streamlit, and Raspberry Pi edge validation.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://federatedenergyprediction.streamlit.app/)

**Live demo:** https://federatedenergyprediction.streamlit.app/  
**Repository:** https://github.com/alperen4066/federated_energy_prediction

---

## Overview

This project investigates whether **Federated Learning (FL)** can forecast household energy consumption while keeping raw household data local.

The work has two connected stages:

1. **Original research:** compare Centralized Learning and Federated Learning, and study the effect of client count, communication rounds, and IID/non-IID data.
2. **Edge-validation extension:** move one federated household client from software simulation to a **real Raspberry Pi 4**, measure its computational cost, compare it with a matched laptop control, scale the deployment to five clients, and test operation when one expected client is unavailable.

The forecasting model is based on a **GRU encoder-decoder** and the federated workflow is implemented with the **Flower** framework using **FedAvg** aggregation.

> **Important:** Federated Learning improves **data locality** because raw household data does not need to be sent to the server. It does **not** by itself guarantee formal privacy or GDPR compliance.

---

## Research Question

> **How effectively can Federated Learning predict household energy consumption while preserving data locality compared with centralized training?**

The project addresses six areas:

- Federated Learning principles and FedAvg aggregation
- Household energy dataset selection and preprocessing
- Federated implementation with local client training
- Centralized vs Federated forecasting performance
- Effect of client participation, communication rounds, and non-IID data
- Privacy, GDPR-oriented data minimization, and remaining FL limitations

---

## Why This Matters

Fine-grained household energy data can reveal sensitive patterns such as:

- occupancy and absence
- daily routines
- appliance usage
- sleeping and activity periods

A centralized approach collects training data in one place. Federated Learning instead allows each household to train locally and contribute model updates to a shared global model.

```text
CENTRALIZED

House 1 data ─┐
House 2 data ─┼──> Central training ──> Centralized GRU
House N data ─┘


FEDERATED

House 1 ──> Local GRU training ─┐
House 2 ──> Local GRU training ─┼──> FedAvg ──> Global GRU
House N ──> Local GRU training ─┘
```

---

## Live Application

The Streamlit application has three main tabs.

### Forecast

- Upload a household energy CSV
- Select **Central**, **Federated**, or **Best (auto)**
- Generate a four-step / one-hour forecast
- Compare prediction vs ground truth
- View MAE and RMSE
- Inspect the uploaded sample distribution

### Dashboard

- Explore the original FL experiments
- Filter by experiment type
- Compare MAE, RMSE, and R²
- View the added Raspberry Pi / edge-validation experiments
- Compare Centralized vs Federated results

Current edge experiment groups include:

- `edge_2client_hybrid`
- `edge_pc_control`
- `edge_5client_hybrid`
- `edge_4of5_availability`

### Details

- Verify model artifacts
- Verify scaler artifacts
- Check experiment files
- Inspect application status and paths

---

## Data

The current reproducibility workflow uses **REFIT household electricity data**.

Each household can act as an independent FL client.

### Expected Forecast CSV Columns

```text
Time
Aggregate
Appliance1
Appliance2
Appliance3
Appliance4
Appliance5
Appliance6
Appliance7
Appliance8
Appliance9
```

### Appliance Mapping

| Column | Meaning |
|---|---|
| `Aggregate` | Total household power |
| `Appliance1` | Fridge |
| `Appliance2` | Chest Freezer |
| `Appliance3` | Upright Freezer |
| `Appliance4` | Tumble Dryer |
| `Appliance5` | Washing Machine |
| `Appliance6` | Dishwasher |
| `Appliance7` | Computer Site |
| `Appliance8` | Television Site |
| `Appliance9` | Electric Heater |

### Preprocessing

The forecasting pipeline:

```text
Raw household measurements
        ↓
15-minute resampling
        ↓
feature preparation / scaling
        ↓
96 historical time steps
        ↓
GRU encoder-decoder
        ↓
4 future time steps
```

Key settings:

- **15-minute** resampling interval
- **96** input time steps
- **4** output steps
- **15** model features
- forecast horizon: **1 hour**

> Full REFIT CSV files are intentionally not stored in the Git repository because of their size. They should be downloaded separately for full training reproduction.

---

## Forecasting Model

The project uses a **GRU encoder-decoder** for multivariate time-series forecasting.

### Edge-validation GRU

```text
Input: (96, 15)
      ↓
GRU Encoder — 128 units
      ↓
Last context state
      ↓
RepeatVector — 4 steps
      ↓
GRU Decoder — 128 units
      ↓
Dropout — 0.2
      ↓
TimeDistributed Dense(1)
      ↓
Output: (4, 1)
```

**Verified edge-validation model size:** `154,881` trainable parameters.

> This parameter count refers to the model used in the new edge-validation implementation. The Streamlit application uses the previously converged saved Centralized and Federated model artifacts from the original research workflow.

### Why GRU?

GRU was selected because it:

- is designed for sequential/time-series data
- captures temporal dependencies
- is lighter than an LSTM with a comparable hidden size
- is practical for repeated client-side training
- is better suited to resource-constrained edge validation than a heavier architecture

---

## Centralized vs Federated Learning

### Centralized

All training data are available to one training process.

**Advantages**

- simpler optimization
- full visibility of the combined training distribution
- stronger predictive performance in this study

**Trade-off**

- raw household data must be collected centrally

### Federated

Each household trains the same GRU architecture using only local data.

The server:

1. initializes / distributes the global model
2. selects participating clients
3. receives locally updated model parameters
4. aggregates them with **Federated Averaging (FedAvg)**
5. creates the next global model

FedAvg is weighted by the number of local training samples, so clients with more examples have proportionally more influence.

---

## Flower: Simulation and Real Edge Deployment

The project uses **Flower** in two different stages.

### Original Research — Flower Simulation

The original experiments used simulated federated clients to study:

- different client counts
- different communication-round counts
- IID vs non-IID behavior
- Centralized vs Federated forecasting

### Raspberry Pi Extension — Flower App Deployment

The extension moves beyond pure simulation.

```text
                    Flower ServerApp
                    FedAvg Strategy
                         │
                      SuperLink
                         │
        ┌────────────────┼────────────────┐
        │                │                │
     SuperNode        SuperNode        SuperNodes
    Raspberry Pi      WSL Laptop      WSL Laptop
      House 1           House 2        Houses 3–5
        │                │                │
    ClientApp        ClientApp        ClientApps
        │                │                │
  Local GRU train   Local GRU train   Local GRU train
```

The Raspberry Pi acts as a **real federated client**, not only an inference device.

It performs:

- REFIT House 1 preprocessing
- local GRU training
- model parameter exchange
- federated evaluation
- resource telemetry collection

---

## Experimental Results

### Original Centralized vs Federated Comparison

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Centralized | **0.0291** | **0.0622** | **0.7300** |
| Federated | 0.0355 | 0.0814 | 0.5380 |

The Centralized model achieved higher predictive accuracy, while the Federated approach maintained raw-data locality.

### Original Federated Experiment Findings

For the 10-client round-count experiment:

| Rounds | MAE | RMSE | R² |
|---:|---:|---:|---:|
| 5 | 0.0338 | 0.0722 | 0.6373 |
| 10 | **0.0325** | **0.0707** | **0.6525** |
| 20 | 0.0357 | 0.0825 | 0.5267 |

More rounds did **not** automatically produce better generalization.

The matching IID/non-IID experiment also showed slightly stronger performance for IID data.

---

## Raspberry Pi Edge Validation

### Repeated 2-Client Hybrid Runs

Configuration:

- House 1: **Raspberry Pi 4**
- House 2: **WSL laptop client**
- 1 local epoch
- 1 federated round
- FedAvg
- same forecasting workflow

### Hardware Comparison

| Result | Raspberry Pi / Hybrid | Matched PC Control |
|---|---:|---:|
| House 1 local training | **13.96 min mean** | **4.34 min** |
| Local slowdown | **3.21×** | baseline |
| Complete federated round | **17.00 min mean** | **5.42 min** |
| Round slowdown | **3.13×** | baseline |

Raspberry Pi resource observations:

- mean peak process RAM: ~**1.67 GB**
- mean CPU utilization: ~**34%**
- maximum observed temperature: **59.89 °C**

The key edge finding was not a failure to train. The main practical limitation was **speed**.

In synchronous FedAvg, the server must wait for the slower participating client before aggregation can continue, producing a clear **straggler effect**.

### Standalone Raspberry Pi Feasibility Benchmark

A standalone one-epoch Pi benchmark produced a low/negative R² because the model was intentionally under-trained.

- one local epoch already required about **14 minutes**
- the benchmark was used to validate execution and resource cost
- it was **not** used as the final converged application model

The final Streamlit demo therefore uses the previously converged saved models from the original training workflow.

---

## Five-Client Hardware-in-the-Loop Deployment

A larger hybrid experiment used:

- House 1 — Raspberry Pi 4
- Houses 2–5 — WSL clients

Result:

- **5/5** clients sampled
- **5/5** training results received
- **0 failures**
- **5/5** evaluation results received
- **0 failures**

One-round aggregate result:

| MAE | RMSE | R² | Round Time |
|---:|---:|---:|---:|
| 0.028147 | 0.049249 | 0.203494 | 17.01 min |

> These one-round edge results answer a deployment-feasibility question and should not be directly compared with the fully converged multi-round experiments as if they were identical experimental conditions.

---

## Client Availability Experiment

House 1 / Raspberry Pi was unavailable before the round, and the minimum participation requirement was reduced to four clients.

Remaining participants:

- House 2
- House 3
- House 4
- House 5

Result:

- **4/4** clients completed training
- **4/4** clients completed evaluation
- **0 failures**

| MAE | RMSE | R² | Round Time |
|---:|---:|---:|---:|
| 0.027713 | 0.052230 | 0.160655 | 8.26 min |

This demonstrates **client availability handling**, not complete fault tolerance.

A full fault-tolerance study would additionally test failures during local training, communication interruption, timeout/retry behavior, and recovery.

---

## Quick Start

### Option 1 — Use the Live Demo

Open:

https://federatedenergyprediction.streamlit.app/

No local installation is required.

### Option 2 — Run Locally

#### 1. Clone the repository

```bash
git clone https://github.com/alperen4066/federated_energy_prediction.git
cd federated_energy_prediction
```

#### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

#### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Start Streamlit

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

No Azure Resource Group, API key, account secret, or cloud infrastructure is required for local use.

---

## Repository Structure

```text
federated_energy_prediction/
│
├── central_outputs/              # Saved centralized model artifacts
├── dashboard/
│   ├── app.py                    # Streamlit application entry point
│   ├── assets/                   # Dashboard visual assets
│   └── sample_input_data/        # Demo CSV samples
│
├── data/                         # Local REFIT data (large CSVs are Git-ignored)
│
├── edge-fl/                      # Raspberry Pi / Flower App extension
│   ├── edge_energy/
│   │   ├── client_app.py
│   │   ├── server_app.py
│   │   └── task.py
│   ├── analysis/                 # Final edge analysis and figures
│   ├── experiment_results/       # Archived edge experiments
│   └── pyproject.toml
│
├── fed_outputs/                  # Saved federated model artifacts
├── outputs/
│   ├── experiments/              # Original FL experiment outputs
│   └── new_experiment_results.csv
│
├── scalers/                      # Saved preprocessing scalers
├── scripts/                      # Utility / experiment scripts
├── src/                          # Original project source
├── src_new/                      # Updated training/experiment source
│
├── experiment_fed.ipynb
├── federated_cent_model_final.ipynb
├── requirements.txt
├── run_all.sh
└── README.md
```

---

## Reproducing the Research

There are three levels of reproduction.

### 1. Reproduce the Demo

Use the saved model/scaler artifacts and launch:

```bash
streamlit run dashboard/app.py
```

### 2. Reproduce the Original Training Experiments

Use the original notebooks/scripts and the required household datasets.

The original experiment outputs include:

- client-count experiments
- round-count experiments
- IID vs non-IID experiments
- Centralized vs Federated evaluation

### 3. Reproduce the Raspberry Pi Extension

The edge extension uses a separate Flower App environment.

Verified development setup:

- Raspberry Pi 4 Model B
- ARM64
- 8 GB RAM
- Python 3.12 environment
- TensorFlow 2.21
- Flower 1.35
- laptop/WSL server and additional clients

Because raw REFIT datasets are large and excluded from Git, download the required `CLEAN_House*.csv` files separately before running full edge training.

See the project **Installation Manual** and **Appendices** for the complete hardware-in-the-loop reproduction procedure.

---

## Evaluation Metrics

### MAE — Mean Absolute Error

Average absolute difference between predicted and true values.

**Lower is better.**

### RMSE — Root Mean Squared Error

Like MAE, but penalizes larger errors more strongly.

**Lower is better.**

### R² — Coefficient of Determination

Measures how much variance in the target is explained by the model.

**Higher is better.**  
R² can be negative when a model is severely under-trained or performs worse than a simple mean predictor.

---

## Privacy and Security

### What this FL implementation provides

- raw household datasets remain on the corresponding clients during federated training
- the server aggregates model parameters instead of collecting raw CSV files
- decentralized training reduces direct raw-data exposure

### What it does not guarantee

Standard Federated Learning does **not** automatically provide:

- formal differential privacy
- secure aggregation
- protection from all gradient/model inversion attacks
- automatic GDPR compliance

Possible future improvements:

- Differential Privacy
- Secure Aggregation
- encrypted communication
- stronger authentication and access control
- privacy leakage testing


---

## Technology Stack

- **Python**
- **TensorFlow / Keras**
- **Flower**
- **NumPy**
- **Pandas**
- **scikit-learn**
- **joblib**
- **Matplotlib**
- **Plotly**
- **Streamlit**
- **Raspberry Pi 4**
- **WSL / Linux**

---

## Key References

- H. B. McMahan *et al.*, “Communication-Efficient Learning of Deep Networks from Decentralized Data,” AISTATS, 2017.
- K. Cho *et al.*, “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” EMNLP, 2014.
- J. Chung *et al.*, “Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling,” 2014.
- Flower — https://flower.ai/
- REFIT Electrical Load Measurements dataset — University of Strathclyde / REFIT project.
- European Union — General Data Protection Regulation (GDPR).

For the complete IEEE-formatted bibliography, refer to the project **References** document.

---

## Project Status

✅ Centralized forecasting model  
✅ Federated GRU model  
✅ Flower-based simulation experiments  
✅ Client-count experiments  
✅ Round-count experiments  
✅ IID vs non-IID experiments  
✅ Streamlit dashboard  
✅ Raspberry Pi local GRU training  
✅ Raspberry Pi federated client  
✅ Matched laptop control  
✅ Repeated hybrid edge runs  
✅ Five-client hardware-in-the-loop deployment  
✅ Client availability experiment  
✅ Final analysis and reproducibility package  

---

## Academic Use

This repository is intended as an academic research and reproducibility artifact for household energy forecasting and Federated Learning.

When reusing the project:

- cite the original datasets and research papers
- clearly distinguish simulated FL from physical edge validation
- do not claim that standard FL guarantees privacy
- keep the original experiment configuration with any reported results
