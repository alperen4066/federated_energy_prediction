import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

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


# ---------------- Page config ----------------
st.set_page_config(page_title="Energy Forecast", page_icon="⚡", layout="wide")  # keep this near the top [web:555]


def load_css(path: str = "assets/styles.css"):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

# Robust logo path (works no matter where you run `streamlit run ...`) [web:541][web:534]
APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "assets" / "logo.png"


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


@st.cache_resource
def load_scalers(choice: str):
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
    return times_last, ytrue_last, ypred_last


def make_plot(times, ytrue, ypred):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=times, y=ypred, mode="lines+markers", name="Prediction",
        line=dict(width=4, color="#06b6d4"),
        marker=dict(size=9, color="#06b6d4"),
        fill="tozeroy",
        fillcolor="rgba(6,182,212,0.12)",
        hovertemplate="Time: %{x}<br>Pred: %{y:.2f} W<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=times, y=ytrue, mode="lines+markers", name="True",
        line=dict(width=4, color="#7c3aed"),
        marker=dict(size=9, color="#7c3aed"),
        hovertemplate="Time: %{x}<br>True: %{y:.2f} W<extra></extra>"
    ))

    fig.update_layout(
        height=430,
        margin=dict(l=12, r=12, t=40, b=10),
        title=dict(text="Next steps prediction (Watts)", x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False),
        font=dict(color="rgba(255,255,255,0.90)")
    )
    return fig


def kpi_card(label: str, value: str, icon: str):
    st.markdown(
        f"""
        <div class="card">
          <div class="kpi">
            <div class="kpi-left">
              <div class="kpi-label">{label}</div>
              <div class="kpi-value">{value}</div>
            </div>
            <div class="kpi-icon">{icon}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown('<div class="sb-brand">', unsafe_allow_html=True)

    if LOGO_PATH.exists():
        # Center + keep small
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            st.markdown('<div class="sb-logo">', unsafe_allow_html=True)
            st.image(str(LOGO_PATH), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.caption(f"Logo missing: {LOGO_PATH}")

    st.markdown('<p class="sb-title">Energy Forecast</p>', unsafe_allow_html=True)
    st.markdown('<p class="sb-sub">Central vs Federated inference</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("## Controls")
    model_choice = st.selectbox("Model", ["Best (auto)", "Central", "Federated"])
    uploaded = st.file_uploader("Upload CSV (Time, Aggregate, Appliance1..9)", type=["csv"])
    st.markdown("---")
    show_debug = st.toggle("Debug mode", value=False)
    st.caption("For demos: Debug off looks cleaner.")


# ---------------- Hero ----------------
st.markdown(
    """
    <div class="hero">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
        <div>
          <div class="hero-title">Energy Forecast Dashboard</div>
          <div class="hero-sub">• Central vs Federated inference • 15-minute resampling</div>
        </div>
        <div class="pill"><span class="pill-dot"></span> Ready</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")


if uploaded is None:
    st.info("Upload a CSV to start.")
    st.stop()

df_raw = pd.read_csv(uploaded)


# ---------------- Run inference ----------------
choices_to_try = ["Central", "Federated"] if model_choice == "Best (auto)" else [model_choice]
results = {}
skipped = []

for choice in choices_to_try:
    try:
        model = load_model(choice)
        agg_scaler, app_scaler = load_scalers(choice)

        df, X, idx = make_sequences_strict(df_raw, agg_scaler, app_scaler)
        _require(len(X) > 0, f"{choice}: Need at least {SEQLEN + OUTSTEPS} rows after resampling (got {len(df)}).")

        times_last, ytrue_last, ypred_last = predict_last_window(model, agg_scaler, X, idx, df)

        results[choice] = dict(
            df=df, X=X,
            times_last=times_last,
            ytrue_last=ytrue_last,
            ypred_last=ypred_last,
            mae_model=mae(ytrue_last, ypred_last),
        )
    except Exception as e:
        skipped.append(f"{choice} skipped: {e}")

if model_choice == "Best (auto)":
    for s in skipped:
        st.warning(s)

_require(len(results) > 0, "No usable model found. Check model/scaler files.")

best = min(results.keys(), key=lambda k: results[k]["mae_model"])
r = results[best]


# ---------------- KPIs ----------------
c1, c2, c3, c4 = st.columns(4)
with c1: kpi_card("Selected model", best, "🧠")
with c2: kpi_card("MAE (last horizon)", f"{r['mae_model']:.2f} W", "📉")
with c3: kpi_card("Rows (resampled)", f"{len(r['df'])}", "🧾")
with c4: kpi_card("Sequences", f"{len(r['X'])}", "🧩")

st.write("")


# ---------------- Tabs ----------------
tab1, tab2 = st.tabs(["Forecast", "Details"])

with tab1:
    left, right = st.columns([1.1, 1.9], vertical_alignment="top")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Latest forecast")
        table = pd.DataFrame({
            "Time": r["times_last"],
            "True (W)": np.round(r["ytrue_last"], 3),
            "Pred (W)": np.round(r["ypred_last"], 3),
            "Abs error (W)": np.round(np.abs(r["ytrue_last"] - r["ypred_last"]), 3),
        })
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(make_plot(r["times_last"], r["ytrue_last"], r["ypred_last"]), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Debug / artifacts")

    if show_debug:
        st.write("Central model:", os.path.exists(CENTRAL_MODEL_PATH), CENTRAL_MODEL_PATH)
        st.write("Federated model:", os.path.exists(FED_MODEL_PATH), FED_MODEL_PATH)
        st.write("Scaler dir:", os.path.exists(SCALER_DIR), SCALER_DIR)
        st.write("Central scalers:", os.path.exists(CENTRAL_AGG_SCALER), os.path.exists(CENTRAL_APP_SCALER))
        st.write("Federated scalers:", os.path.exists(FED_AGG_SCALER), os.path.exists(FED_APP_SCALER))
    else:
        st.info("Enable 'Debug mode' in the sidebar to show artifacts.")

    st.markdown("</div>", unsafe_allow_html=True)
