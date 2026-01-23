import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

try:
    import joblib
except Exception:
    joblib = None


# ---------------- Config (MUST match training) ----------------
SEQLEN = 96
OUTSTEPS = 4
RESAMPLE_RULE = "15min"

CENTRAL_MODEL_PATH = "central_outputs/central_model_portable.keras"
FED_MODEL_PATH = "fed_outputs/federated_global_model_portable.keras"

SCALER_DIR = "scalers"
CENTRAL_AGG_SCALER = os.path.join(SCALER_DIR, "central_agg_scaler.joblib")
CENTRAL_APP_SCALER = os.path.join(SCALER_DIR, "central_app_scaler.joblib")
FED_AGG_SCALER = os.path.join(SCALER_DIR, "fed_agg_scaler.joblib")
FED_APP_SCALER = os.path.join(SCALER_DIR, "fed_app_scaler.joblib")

APPLIANCE_COLS = [f"Appliance{i}" for i in range(1, 10)]
FEATURE_COLS = ["Aggregate"] + APPLIANCE_COLS

N_TIME_FEATS = 5
N_MODEL_FEATS = 1 + N_TIME_FEATS + len(APPLIANCE_COLS)  # 15


# ---------------- UI ----------------
st.set_page_config(page_title="Energy Prediction Dashboard", layout="wide")
st.title("Household Energy Prediction (Central vs Federated)")

st.sidebar.header("Model")
model_choice = st.sidebar.selectbox("Select model", ["Best (auto)", "Central", "Federated"])

st.sidebar.header("Input data")
uploaded = st.sidebar.file_uploader(
    "Upload CSV with columns: Time, Aggregate, Appliance1..Appliance9",
    type=["csv"],
)

st.sidebar.header("Options")
show_debug = st.sidebar.checkbox("Show debug details", value=False)


# ---------------- Helpers ----------------
def _require(condition: bool, msg: str):
    if not condition:
        raise ValueError(msg)


def _time_features(index: pd.DatetimeIndex) -> np.ndarray:
    hour = (index.hour + index.minute / 60.0).astype(np.float32)
    sin_h = np.sin(2 * np.pi * hour / 24.0).astype(np.float32)
    cos_h = np.cos(2 * np.pi * hour / 24.0).astype(np.float32)

    dow = index.dayofweek.astype(np.float32)
    sin_d = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
    cos_d = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)

    weekend = (index.dayofweek >= 5).astype(np.float32)
    return np.stack([sin_h, cos_h, sin_d, cos_d, weekend], axis=1).astype(np.float32)


@st.cache_resource
def load_model(choice: str):
    if choice == "Central":
        _require(os.path.exists(CENTRAL_MODEL_PATH), f"Missing model: {CENTRAL_MODEL_PATH}")
        return tf.keras.models.load_model(CENTRAL_MODEL_PATH, compile=False)
    if choice == "Federated":
        _require(os.path.exists(FED_MODEL_PATH), f"Missing model: {FED_MODEL_PATH}")
        return tf.keras.models.load_model(FED_MODEL_PATH, compile=False)
    raise ValueError("Unknown model choice")


def _load_scalers_for(choice: str):
    _require(joblib is not None, "joblib is required. Install: `pip install joblib`.")

    if choice == "Central":
        _require(os.path.exists(CENTRAL_AGG_SCALER), f"Missing scaler: {CENTRAL_AGG_SCALER}")
        _require(os.path.exists(CENTRAL_APP_SCALER), f"Missing scaler: {CENTRAL_APP_SCALER}")
        return joblib.load(CENTRAL_AGG_SCALER), joblib.load(CENTRAL_APP_SCALER)

    if choice == "Federated":
        _require(os.path.exists(FED_AGG_SCALER), f"Missing scaler: {FED_AGG_SCALER}")
        _require(os.path.exists(FED_APP_SCALER), f"Missing scaler: {FED_APP_SCALER}")
        return joblib.load(FED_AGG_SCALER), joblib.load(FED_APP_SCALER)

    raise ValueError("Unknown model choice")


def _ensure_schema_and_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    _require("Time" in df.columns, "Missing required column: Time")
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    _require(len(missing) == 0, f"Missing required columns: {missing}")

    df = df[["Time"] + FEATURE_COLS]

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()

    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)

    df = df.resample(RESAMPLE_RULE).mean().ffill().bfill()

    df = df[df["Aggregate"] >= 0]
    for c in APPLIANCE_COLS:
        df[c] = df[c].clip(lower=0)

    return df


def make_sequences_strict(df_raw: pd.DataFrame, agg_scaler, app_scaler):
    df = _ensure_schema_and_types(df_raw)

    agg_scaled = agg_scaler.transform(df[["Aggregate"]].values).astype(np.float32)
    apps_scaled = app_scaler.transform(df[APPLIANCE_COLS].values).astype(np.float32)
    tfeat = _time_features(df.index)

    feats = np.concatenate([agg_scaled, tfeat, apps_scaled], axis=1).astype(np.float32)
    _require(feats.shape[1] == N_MODEL_FEATS,
             f"Feature count mismatch: got {feats.shape[1]} expected {N_MODEL_FEATS}")

    X, idx = [], []
    for t in range(0, len(df) - SEQLEN - OUTSTEPS + 1):
        t0 = t + SEQLEN
        X.append(feats[t:t0, :])
        idx.append(df.index[t0:t0 + OUTSTEPS])

    X = np.asarray(X, dtype=np.float32)
    return df, X, idx


def mae(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def predict_last_window(model, agg_scaler, X, idx, df):
    yp_scaled = model.predict(X, verbose=0).reshape(len(X), OUTSTEPS)
    yp_real = agg_scaler.inverse_transform(yp_scaled.reshape(-1, 1)).reshape(len(X), OUTSTEPS)

    last_i = len(X) - 1
    times_last = idx[last_i]

    ytrue_last = df.loc[times_last, "Aggregate"].values.astype(np.float32)
    ypred_last = yp_real[last_i].astype(np.float32)
    ypred_last_scaled = yp_scaled[last_i].astype(np.float32)
    return times_last, ytrue_last, ypred_last, ypred_last_scaled


# ---------------- Main ----------------
if uploaded is None:
    st.info("Upload a CSV to start. Required columns: Time, Aggregate, Appliance1..Appliance9")
    st.stop()

df_raw = pd.read_csv(uploaded)

choices_to_try = ["Central", "Federated"] if model_choice == "Best (auto)" else [model_choice]
results = {}
skipped = []

for choice in choices_to_try:
    try:
        model = load_model(choice)
        agg_scaler, app_scaler = _load_scalers_for(choice)

        df, X, idx = make_sequences_strict(df_raw, agg_scaler, app_scaler)
        _require(len(X) > 0, f"{choice}: Need at least {SEQLEN + OUTSTEPS} rows after resampling (got {len(df)}).")

        times_last, ytrue_last, ypred_last, ypred_last_scaled = predict_last_window(
            model=model, agg_scaler=agg_scaler, X=X, idx=idx, df=df
        )

        results[choice] = {
            "df": df,
            "X": X,
            "idx": idx,
            "times_last": times_last,
            "ytrue_last": ytrue_last,
            "ypred_last": ypred_last,
            "ypred_last_scaled": ypred_last_scaled,
            "mae_model": mae(ytrue_last, ypred_last),
        }
    except Exception as e:
        skipped.append(f"{choice} skipped: {e}")

if model_choice == "Best (auto)":
    for s in skipped:
        st.warning(s)

_require(len(results) > 0, "No usable model found. Check model/scaler files in your project.")

best = min(results.keys(), key=lambda k: results[k]["mae_model"])
r = results[best]

st.success(f"Selected model: {best} | MAE(on last horizon)={r['mae_model']:.2f}W")
st.write("Rows after resampling:", len(r["df"]), "| Sequences:", len(r["X"]))

if show_debug:
    st.subheader("Windowing sanity check")
    example_i = max(0, len(r["X"]) - 3)
    t0 = example_i + SEQLEN
    st.write(
        {
            "Example sequence index i": example_i,
            "X covers": f"[{r['df'].index[example_i]} .. {r['df'].index[t0-1]}] (len={SEQLEN})",
            "y covers": f"[{r['df'].index[t0]} .. {r['df'].index[t0+OUTSTEPS-1]}] (len={OUTSTEPS})",
        }
    )

st.subheader("Latest forecast")
st.write(pd.DataFrame({
    "Time": r["times_last"],
    "True (W)": r["ytrue_last"],
    "Pred (W)": r["ypred_last"],
}))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(r["times_last"], r["ytrue_last"], marker="o", label="True (W)")
ax.plot(r["times_last"], r["ypred_last"], marker="o", label="Pred (W)")
ax.set_title("Next steps prediction (Watts)")
ax.set_xlabel("Time")
ax.set_ylabel("Aggregate (W)")
ax.legend()
st.pyplot(fig)

if show_debug:
    fig2, ax2 = plt.subplots(figsize=(10, 3))
    ax2.plot(r["times_last"], r["ypred_last_scaled"], marker="o")
    ax2.set_title("Next steps prediction (scaled)")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Scaled energy")
    st.pyplot(fig2)

    st.subheader("Artifacts present")
    st.write("Central model:", os.path.exists(CENTRAL_MODEL_PATH), CENTRAL_MODEL_PATH)
    st.write("Federated model:", os.path.exists(FED_MODEL_PATH), FED_MODEL_PATH)
    st.write("Scaler dir:", os.path.exists(SCALER_DIR), SCALER_DIR)
    st.write("Central scalers:", os.path.exists(CENTRAL_AGG_SCALER), os.path.exists(CENTRAL_APP_SCALER))
    st.write("Federated scalers:", os.path.exists(FED_AGG_SCALER), os.path.exists(FED_APP_SCALER))
