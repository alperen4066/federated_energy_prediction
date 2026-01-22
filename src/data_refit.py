import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

APPLIANCE_COLS = [f"Appliance{i}" for i in range(1, 10)]

def _read_csv_robust(path: str) -> pd.DataFrame:
    """Handles normal CSV and the case where everything loads into one column."""
    df = pd.read_csv(path)

    # Single-column "comma-separated in column A" case
    if df.shape[1] == 1:
        only_col = df.columns[0]
        if df[only_col].astype(str).str.contains(",").any():
            expanded = df[only_col].astype(str).str.split(",", expand=True)

            # Detect header row embedded as first row
            first_row = expanded.iloc[0].tolist()
            if "Time" in first_row and "Aggregate" in first_row:
                expanded.columns = [str(x).strip() for x in first_row]
                expanded = expanded.iloc[1:].reset_index(drop=True)
            df = expanded

    df.columns = [str(c).strip() for c in df.columns]
    return df

def load_refit_house_csv(data_dir: str, house_id: int) -> pd.DataFrame:
    candidates = [f"CLEAN_House{house_id}.csv", f"House{house_id}.csv", f"house_{house_id}.csv"]
    for name in candidates:
        fp = os.path.join(data_dir, name)
        if os.path.exists(fp):
            df = _read_csv_robust(fp)
            if "Time" not in df.columns:
                raise ValueError(f"'Time' not found in {fp}. Columns: {df.columns.tolist()}")
            df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
            df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
            return df
    raise FileNotFoundError(f"Could not find file for house {house_id} in {data_dir}")

def resample_and_clean(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.resample(rule).mean()
    df = df.ffill().bfill()
    df[df < 0] = 0
    return df

def add_time_features(index: pd.DatetimeIndex) -> np.ndarray:
    # hour-of-day
    hour = index.hour + index.minute / 60.0
    sin_h = np.sin(2 * np.pi * hour / 24.0)
    cos_h = np.cos(2 * np.pi * hour / 24.0)

    # day-of-week
    dow = index.dayofweek.astype(float)
    sin_d = np.sin(2 * np.pi * dow / 7.0)
    cos_d = np.cos(2 * np.pi * dow / 7.0)

    weekend = (index.dayofweek >= 5).astype(float)

    return np.stack([sin_h, cos_h, sin_d, cos_d, weekend], axis=1).astype(np.float32)

def make_supervised_seq2seq(multifeat: np.ndarray, seq_len: int, out_steps: int):
    """
    multifeat: (T, n_features)
    X: (N, seq_len, n_features)
    y: (N, out_steps, 1)  -> Aggregate only (feature 0) for next out_steps
    """
    X, y = [], []
    T = len(multifeat)
    end = T - seq_len - out_steps + 1
    for i in range(end):
        X.append(multifeat[i:i+seq_len, :])
        future = multifeat[i+seq_len:i+seq_len+out_steps, 0]   # Aggregate only
        y.append(future.reshape(out_steps, 1))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def time_split(X, y, train_frac, val_frac):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return (
        (X[:n_train], y[:n_train]),
        (X[n_train:n_train+n_val], y[n_train:n_train+n_val]),
        (X[n_train+n_val:], y[n_train+n_val:]),
    )

def prepare_federated_refit(
    data_dir: str,
    house_ids,
    target_col="Aggregate",
    resample_rule="15min",
    seq_len=96,
    out_steps=4,
    train_frac=0.7,
    val_frac=0.15,
    use_appliance_features=True,
):
    federated = {}
    scalers = {}  # per-house Aggregate scaler (for watts conversion)

    for hid in house_ids:
        df = load_refit_house_csv(data_dir, hid)
        if target_col not in df.columns:
            raise ValueError(f"{target_col} not found for house {hid}. Columns: {df.columns.tolist()}")

        df = resample_and_clean(df, resample_rule)

        # Aggregate scaler (watts <-> scaled)
        agg_watts = df[target_col].values.reshape(-1, 1).astype(np.float32)
        scaler = MinMaxScaler()
        agg_scaled = scaler.fit_transform(agg_watts).astype(np.float32)  # (T,1)
        scalers[hid] = scaler

        tf = add_time_features(df.index)  # (T,5)

        # Appliances (optional)
        apps = None
        if use_appliance_features:
            app_list = []
            for c in APPLIANCE_COLS:
                if c in df.columns:
                    app_list.append(df[c].values.reshape(-1, 1).astype(np.float32))
            if len(app_list) > 0:
                apps_raw = np.concatenate(app_list, axis=1)
                apps = MinMaxScaler().fit_transform(apps_raw).astype(np.float32)

        if apps is None:
            multifeat = np.concatenate([agg_scaled, tf], axis=1)
        else:
            multifeat = np.concatenate([agg_scaled, tf, apps], axis=1)

        X, y = make_supervised_seq2seq(multifeat, seq_len=seq_len, out_steps=out_steps)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = time_split(X, y, train_frac, val_frac)

        federated[hid] = {
            "X_train": Xtr, "y_train": ytr,
            "X_val": Xva, "y_val": yva,
            "X_test": Xte, "y_test": yte,
        }

    return federated, scalers

def stack_centralized(federated: dict):
    Xtr = np.concatenate([d["X_train"] for d in federated.values()], axis=0)
    ytr = np.concatenate([d["y_train"] for d in federated.values()], axis=0)
    Xva = np.concatenate([d["X_val"] for d in federated.values()], axis=0)
    yva = np.concatenate([d["y_val"] for d in federated.values()], axis=0)
    Xte = np.concatenate([d["X_test"] for d in federated.values()], axis=0)
    yte = np.concatenate([d["y_test"] for d in federated.values()], axis=0)
    return {"X_train": Xtr, "y_train": ytr, "X_val": Xva, "y_val": yva, "X_test": Xte, "y_test": yte}
