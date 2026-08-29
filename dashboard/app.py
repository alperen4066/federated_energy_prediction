import os
from pathlib import Path
from glob import glob

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go
import plotly.express as px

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


# ---------------- Experiments / dashboard assets ----------------
EXPERIMENTS_CSV_PATH = "outputs/new_experiment_results.csv"
EXPERIMENTS_CSV_SEP = ";"

COMPARISON_PNG_PATH = "dashboard/assets/central_vs_fed_metrics.png"
COMPARISON_PNG_WIDTH = 1900  # px (try 700–1000)


# ---------------- Client distribution (houses) ----------------
CLIENT_DATA_DIR = "data"
CLIENT_PATTERN = "CLEAN_House*.csv"   # expects data/CLEAN_House1.csv etc.
CLIENT_VALUE_COL = "Aggregate"        # boxplot on this column


# ---------------- Page config ----------------
st.set_page_config(page_title="Energy Forecast", page_icon="⚡", layout="wide")


def load_css(path: str = "assets/styles.css"):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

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
    _require(
        feats.shape[1] == N_MODEL_FEATS,
        f"Feature count mismatch: got {feats.shape[1]} expected {N_MODEL_FEATS}",
    )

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


def rmse(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def predict_last_window(model, agg_scaler, X, idx, df):
    yp_scaled = model.predict(X, verbose=0).reshape(len(X), OUTSTEPS)
    yp_real = agg_scaler.inverse_transform(yp_scaled.reshape(-1, 1)).reshape(len(X), OUTSTEPS)

    last_i = len(X) - 1
    times_last = idx[last_i]
    ytrue_last = df.loc[times_last, "Aggregate"].values.astype(np.float32)
    ypred_last = yp_real[last_i].astype(np.float32)
    return times_last, ytrue_last, ypred_last


def make_forecast_plot(times, ytrue, ypred):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=times, y=ytrue, mode="lines+markers", name="True",
        line=dict(width=3, color="#7c3aed"),
        marker=dict(size=6, color="#7c3aed"),
        hovertemplate="Time: %{x}<br>True: %{y:.2f} W<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=times, y=ypred, mode="lines+markers", name="Prediction",
        line=dict(width=3, color="#06b6d4"),
        marker=dict(size=6, color="#06b6d4"),
        fill="tozeroy",
        fillcolor="rgba(6,182,212,0.12)",
        hovertemplate="Time: %{x}<br>Pred: %{y:.2f} W<extra></extra>"
    ))

    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=45, b=10),
        title=dict(text="Next steps prediction (Watts)", x=0.01),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    return fig


def make_distribution_plot(values: np.ndarray, sample_n: int = 220, nbins: int = 45):
    x = np.asarray(values, dtype=np.float32)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return go.Figure()

    rng = np.random.default_rng(42)
    sample_n = int(min(sample_n, len(x)))
    sample = rng.choice(x, size=sample_n, replace=False) if sample_n > 0 else x

    hist_y, hist_edges = np.histogram(x, bins=nbins, density=True)
    hist_x = 0.5 * (hist_edges[1:] + hist_edges[:-1])

    window = 5
    kernel = np.ones(window, dtype=np.float32) / window
    smooth_y = np.convolve(hist_y, kernel, mode="same")

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=x,
        nbinsx=nbins,
        histnorm="probability density",
        name="All data",
        marker_color="rgba(59,130,246,0.45)",
        marker_line_color="rgba(59,130,246,0.35)",
        marker_line_width=1,
        opacity=1.0,
    ))

    fig.add_trace(go.Scatter(
        x=hist_x, y=smooth_y, mode="lines",
        name="Density (smoothed)",
        line=dict(color="rgba(30,64,175,0.95)", width=3),
    ))

    fig.add_trace(go.Scatter(
        x=sample,
        y=np.zeros_like(sample),
        mode="markers",
        name=f"Sample (n={sample_n})",
        marker=dict(size=6, color="rgba(16,185,129,0.65)", symbol="line-ns-open"),
        hovertemplate="Value: %{x:.2f}<extra></extra>"
    ))

    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=55, b=10),
        title=dict(text="Customer data distribution (Aggregate)", x=0.01),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Aggregate (W)", showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(title_text="Density", showgrid=True, gridcolor="rgba(0,0,0,0.08)",
                     zeroline=True, zerolinecolor="rgba(0,0,0,0.12)")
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


@st.cache_data(ttl=60)
def load_experiments(csv_path: str):
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path, sep=EXPERIMENTS_CSV_SEP)

    for c in ["MAE", "RMSE", "R2"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")

    if "iid" in df.columns:
        df["iid"] = df["iid"].astype(str).str.strip().str.upper().map({"TRUE": True, "FALSE": False})

    for c in ["num_clients", "num_rounds"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "mode" not in df.columns:
        if "iid" in df.columns:
            df["mode"] = np.where(df["iid"] == True, "Federated (IID)", "Federated (non-IID)")
        else:
            df["mode"] = "Federated"

    return df


# -------- Client distribution across households (SAFE + ATTRACTIVE) --------
@st.cache_data
def load_clients_folder(folder: str, pattern: str, value_col: str, max_rows_per_client: int = 5000):
    files = sorted(glob(os.path.join(folder, pattern)))
    rows = []
    rng = np.random.default_rng(42)

    for fp in files:
        client = Path(fp).stem.replace("CLEAN_", "")
        try:
            d = pd.read_csv(fp, usecols=[value_col], engine="c")
        except Exception:
            continue

        d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
        d = d.dropna(subset=[value_col])

        if len(d) > max_rows_per_client:
            idx = rng.choice(len(d), size=max_rows_per_client, replace=False)
            d = d.iloc[idx]

        d["client"] = client
        rows.append(d[["client", value_col]])

    if not rows:
        return None
    return pd.concat(rows, ignore_index=True)


def make_clients_distribution_plot(df_clients: pd.DataFrame, value_col: str, use_log_y: bool, cap_percentile):
    dfp = df_clients.copy()
    dfp[value_col] = pd.to_numeric(dfp[value_col], errors="coerce")
    dfp = dfp.dropna(subset=[value_col])

    cap_y = None
    if cap_percentile is not None:
        try:
            cap_y = float(dfp[value_col].quantile(float(cap_percentile)))
        except Exception:
            cap_y = None

    fig = px.box(
        dfp,
        x="client",
        y=value_col,
        color="client",
        points=False,  # IMPORTANT: avoid sending raw points to browser
        title=f"{value_col} distribution across clients (sampled)",
    )

    fig.update_layout(
        height=460,
        margin=dict(l=10, r=10, t=55, b=10),
        template="plotly_white",
        showlegend=False,
    )

    fig.update_traces(line=dict(width=2), fillcolor="rgba(59,130,246,0.35)")
    fig.update_xaxes(title_text="Client / Household")
    fig.update_yaxes(title_text=f"{value_col} (W)", showgrid=True, gridcolor="rgba(0,0,0,0.08)")

    if use_log_y:
        fig.update_yaxes(type="log")

    if cap_y is not None and np.isfinite(cap_y) and cap_y > 0:
        if use_log_y:
            fig.update_yaxes(range=[None, np.log10(cap_y)])
        else:
            fig.update_yaxes(range=[0, cap_y])

    return fig


# ---------------- Sidebar (clean) ----------------
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    st.markdown("### Energy Forecast")
    st.caption("Central vs Federated inference")

    st.markdown("## Controls")
    model_choice = st.selectbox("Model", ["Best (auto)", "Central", "Federated"])
    uploaded = st.file_uploader("Upload CSV (Time, Aggregate, Appliance1..9)", type=["csv"])
    st.markdown("---")
    show_debug = st.toggle("Debug mode", value=False)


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

tab_forecast, tab_dashboard, tab_details = st.tabs(["Forecast", "Dashboard", "Details"])


with tab_forecast:
    if uploaded is None:
        st.info("Upload a CSV to start.")
        st.stop()

    df_raw = pd.read_csv(uploaded)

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
                rmse_model=rmse(ytrue_last, ypred_last),
            )
        except Exception as e:
            skipped.append(f"{choice} skipped: {e}")

    if model_choice == "Best (auto)":
        for s in skipped:
            st.warning(s)

    _require(len(results) > 0, "No usable model found. Check model/scaler files.")

    best = min(results.keys(), key=lambda k: results[k]["mae_model"])
    r = results[best]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Selected model", best, "🧠")
    with c2:
        kpi_card("MAE (last horizon)", f"{r['mae_model']:.4f}", "📉")
    with c3:
        kpi_card("RMSE (last horizon)", f"{r['rmse_model']:.4f}", "📐")
    with c4:
        kpi_card("Rows (resampled)", f"{len(r['df'])}", "🧾")
    with c5:
        kpi_card("Sequences", f"{len(r['X'])}", "🧩")

    st.write("")

    top_left, top_right = st.columns([1.1, 1.9], vertical_alignment="top")

    with top_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Latest forecast")
        table = pd.DataFrame({
            "Time": r["times_last"],
            "True (W)": np.round(r["ytrue_last"], 2),
            "Pred (W)": np.round(r["ypred_last"], 2),
            "Abs error (W)": np.round(np.abs(r["ytrue_last"] - r["ypred_last"]), 2),
        })
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with top_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(
            make_forecast_plot(r["times_last"], r["ytrue_last"], r["ypred_last"]),
            use_container_width=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.plotly_chart(
        make_distribution_plot(r["df"]["Aggregate"].values, sample_n=220, nbins=45),
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)


with tab_dashboard:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Experiments")

    exp_df = load_experiments(EXPERIMENTS_CSV_PATH)
    if exp_df is None:
        st.warning(f"Experiments CSV not found: {EXPERIMENTS_CSV_PATH}")
    else:
        f1, f2, f3 = st.columns(3)
        with f1:
            exp_filter = st.multiselect(
                "exp",
                sorted(exp_df["exp"].dropna().unique().tolist()),
                default=sorted(exp_df["exp"].dropna().unique().tolist()),
            )
        with f2:
            iid_filter = st.multiselect(
                "iid",
                sorted(exp_df["iid"].dropna().unique().tolist()),
                default=sorted(exp_df["iid"].dropna().unique().tolist()),
            )
        with f3:
            metric_choice = st.selectbox("Metric", ["MAE", "RMSE", "R2"], index=0)

        view = exp_df.copy()
        if "exp" in view.columns and exp_filter:
            view = view[view["exp"].isin(exp_filter)]
        if "iid" in view.columns and iid_filter:
            view = view[view["iid"].isin(iid_filter)]

        st.dataframe(view, use_container_width=True, hide_index=True)

        st.markdown("#### Comparison chart")
        title = f"{metric_choice} (lower is better)" if metric_choice in ["MAE", "RMSE"] else f"{metric_choice} (higher is better)"

        fig = px.bar(
            view,
            x="run_tag" if "run_tag" in view.columns else "exp",
            y=metric_choice,
            color="mode" if "mode" in view.columns else None,
            barmode="group",
            title=title,
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- Client data distribution across clients --------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Client data distribution (Aggregate)")

    cA, cB, cC = st.columns([1.0, 1.0, 1.2])
    with cA:
        max_rows = st.select_slider("Max samples per client", options=[1000, 2000, 5000, 10000, 20000], value=5000)
    with cB:
        use_log = st.toggle("Log scale (recommended)", value=True)
    with cC:
        cap = st.select_slider("Cap top outliers at percentile", options=[0.95, 0.97, 0.99, 0.995, None], value=0.99)

    df_clients = load_clients_folder(CLIENT_DATA_DIR, CLIENT_PATTERN, CLIENT_VALUE_COL, max_rows_per_client=max_rows)
    if df_clients is None:
        st.info(f"No client files found at {CLIENT_DATA_DIR}/{CLIENT_PATTERN} or missing column '{CLIENT_VALUE_COL}'.")
    else:
        st.plotly_chart(
            make_clients_distribution_plot(df_clients, CLIENT_VALUE_COL, use_log_y=use_log, cap_percentile=cap),
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Centralized vs Federated Comparison")

    if os.path.exists(COMPARISON_PNG_PATH):
        col_l, col_c, col_r = st.columns([1, 3, 1])
        with col_c:
            st.image(COMPARISON_PNG_PATH, width=COMPARISON_PNG_WIDTH)
    else:
        st.warning(f"PNG not found: {COMPARISON_PNG_PATH}")

    st.markdown("</div>", unsafe_allow_html=True)


with tab_details:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Debug / artifacts")

    if show_debug:
        st.write("Central model:", os.path.exists(CENTRAL_MODEL_PATH), CENTRAL_MODEL_PATH)
        st.write("Federated model:", os.path.exists(FED_MODEL_PATH), FED_MODEL_PATH)
        st.write("Scaler dir:", os.path.exists(SCALER_DIR), SCALER_DIR)
        st.write("Central scalers:", os.path.exists(CENTRAL_AGG_SCALER), os.path.exists(CENTRAL_APP_SCALER))
        st.write("Federated scalers:", os.path.exists(FED_AGG_SCALER), os.path.exists(FED_APP_SCALER))
        st.write("Experiments CSV:", os.path.exists(EXPERIMENTS_CSV_PATH), EXPERIMENTS_CSV_PATH)
        st.write("Comparison PNG:", os.path.exists(COMPARISON_PNG_PATH), COMPARISON_PNG_PATH)
        st.write("Client data dir:", os.path.exists(CLIENT_DATA_DIR), CLIENT_DATA_DIR)
    else:
        st.info("Enable 'Debug mode' in the sidebar to show artifacts.")

    st.markdown("</div>", unsafe_allow_html=True)
