import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_refit_house_csv(data_dir: str, house_id: int, time_col="Time") -> pd.DataFrame:
    candidates = [f"CLEAN_House{house_id}.csv", f"House{house_id}.csv", f"house_{house_id}.csv"]
    for name in candidates:
        fp = os.path.join(data_dir, name)
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.set_index(time_col).sort_index()
            return df
    raise FileNotFoundError(f"Could not find REFIT file for house {house_id} in {data_dir}")

def resample_and_clean(series: pd.Series, rule: str) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    s = s.resample(rule).mean()
    s = s.ffill().bfill()
    s = s.clip(lower=0)
    return s

def add_time_features(index: pd.DatetimeIndex) -> np.ndarray:
    # hour-of-day cyclical encoding
    hour = index.hour + index.minute / 60.0
    sin_h = np.sin(2 * np.pi * hour / 24.0)
    cos_h = np.cos(2 * np.pi * hour / 24.0)
    return np.stack([sin_h, cos_h], axis=1).astype(np.float32)

def make_supervised(multifeat: np.ndarray, seq_len: int, horizon: int):
    """
    multifeat: shape (T, n_features)
    y is next-step of feature 0 (Aggregate)
    """
    X, y = [], []
    T = len(multifeat)
    end = T - seq_len - horizon + 1
    for i in range(end):
        X.append(multifeat[i:i+seq_len, :])
        y.append(multifeat[i+seq_len+horizon-1, 0])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def time_split(X, y, train_frac, val_frac):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def prepare_federated_refit(
    data_dir: str,
    house_ids,
    target_col="Aggregate",
    resample_rule="15min",
    seq_len=96,
    horizon=1,
    train_frac=0.7,
    val_frac=0.15,
    add_time_feats=True,
):
    federated = {}
    scalers = {}

    for hid in house_ids:
        df = load_refit_house_csv(data_dir, hid)
        if target_col not in df.columns:
            raise ValueError(f"{target_col} not found in house {hid} columns.")

        s = resample_and_clean(df[target_col], resample_rule)

        # scale Aggregate per-house
        scaler = MinMaxScaler()
        agg = scaler.fit_transform(s.values.reshape(-1, 1)).astype(np.float32).reshape(-1)
        scalers[hid] = scaler

        if add_time_feats:
            tf = add_time_features(s.index)                 # (T, 2)
            multifeat = np.concatenate([agg.reshape(-1, 1), tf], axis=1)  # (T, 3)
        else:
            multifeat = agg.reshape(-1, 1)                  # (T, 1)

        X, y = make_supervised(multifeat, seq_len=seq_len, horizon=horizon)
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
