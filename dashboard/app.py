# dashboard/app.py
import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import keras  # needed for unsafe deserialization

# Allow loading models that contain Lambda layers with Python functions
keras.config.enable_unsafe_deserialization()

# Must match training
SEQLEN = 96
OUTSTEPS = 4
RESAMPLE_RULE = "15min"

CENTRAL_MODEL_PATH = "central_outputs/central_model.keras"
FED_MODEL_PATH = "fed_outputs/federated_global_model.keras"

st.set_page_config(page_title="Energy Prediction Dashboard", layout="wide")
st.title("Household Energy Prediction (Central vs Federated)")

# -------- Sidebar: model selection --------
st.sidebar.header("Model")
model_choice = st.sidebar.selectbox("Select model", ["Best (auto)", "Central", "Federated"])


def load_model(choice: str):
    if choice == "Central":
        return tf.keras.models.load_model(CENTRAL_MODEL_PATH, safe_mode=False)
    if choice == "Federated":
        return tf.keras.models.load_model(FED_MODEL_PATH, safe_mode=False)
    # Best(auto): default to Central given current metrics
    return tf.keras.models.load_model(CENTRAL_MODEL_PATH, safe_mode=False)


# -------- Sidebar: file upload --------
st.sidebar.header("Input data")
uploaded = st.sidebar.file_uploader(
    "Upload CSV with columns: Time, Aggregate", type=["csv"]
)


@st.cache_data
def preprocess_make_sequences(df: pd.DataFrame):
    # parse time + resample
    df = df.copy()
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()

    # resample + fill
    df = df.resample(RESAMPLE_RULE).mean().ffill().bfill()

    # clean non-negative
    df["Aggregate"] = (
        pd.to_numeric(df["Aggregate"], errors="coerce")
        .fillna(method="ffill")
        .fillna(method="bfill")
    )
    df.loc[df["Aggregate"] < 0, "Aggregate"] = 0.0

    # scale (simple: fit scaler on uploaded series)
    scaler = MinMaxScaler()
    agg = scaler.fit_transform(df[["Aggregate"]].values.astype(np.float32))

    # build sequences
    X = []
    idx = []
    for i in range(len(agg) - SEQLEN - OUTSTEPS + 1):
        X.append(agg[i : i + SEQLEN, :])
        idx.append(df.index[i + SEQLEN : i + SEQLEN + OUTSTEPS])

    X = np.asarray(X, dtype=np.float32)  # (N, SEQLEN, 1)
    return df, scaler, X, idx


def plot_forecast(times, y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, y_true, label="True", linewidth=2)
    ax.plot(times, y_pred, label="Pred", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Scaled energy")
    ax.legend()
    st.pyplot(fig)


# -------- Main logic --------
if uploaded is None:
    st.info("Upload a CSV to start. Required columns: Time, Aggregate")
    st.stop()

df_raw = pd.read_csv(uploaded)

# ensure CSV really has commas / proper columns
if not {"Time", "Aggregate"}.issubset(df_raw.columns):
    st.error("CSV must contain columns: Time, Aggregate")
    st.write("Detected columns:", list(df_raw.columns))
    st.stop()

df, scaler, X, idx = preprocess_make_sequences(df_raw)
st.write("Rows after resampling:", len(df), "| Sequences:", len(X))

if len(X) == 0:
    st.error(
        f"Not enough data to build sequences. Need at least {SEQLEN + OUTSTEPS} "
        f"rows after resampling, but got {len(df)}."
    )
    st.stop()

model = load_model(model_choice)

# Predict
yp = model.predict(X, verbose=0)  # (N, OUTSTEPS, 1) if your model matches training
yp = yp.reshape(len(X), OUTSTEPS)

# Show last window forecast
last_i = len(X) - 1
times_last = idx[last_i]
pred_last = yp[last_i]

st.subheader("Latest forecast")
st.write(pd.DataFrame({"Time": times_last, "Pred (scaled)": pred_last}))

# Plot only prediction (no ground truth future available from upload unless user provided it)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(times_last, pred_last, marker="o")
ax.set_title("Next steps prediction (scaled)")
ax.set_xlabel("Time")
ax.set_ylabel("Scaled energy")
st.pyplot(fig)

st.subheader("Model files")
st.write("Central model:", os.path.exists(CENTRAL_MODEL_PATH), CENTRAL_MODEL_PATH)
st.write("Federated model:", os.path.exists(FED_MODEL_PATH), FED_MODEL_PATH)
