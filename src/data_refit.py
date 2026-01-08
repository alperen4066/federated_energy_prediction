import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def load_refit_house_csv(data_dir: str, house_id: int, time_col="Time") -> pd.DataFrame:
    # Common cleaned naming used in many REFIT distributions
    candidates = [
        f"CLEAN_House{house_id}.csv",
        f"House{house_id}.csv",
        f"house_{house_id}.csv",
    ]
    for name in candidates:
        fp = os.path.join(data_dir, name)
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            if time_col in df.columns:
                df[time_col] = pd.to_datetime(df[time_col])
                df = df.set_index(time_col).sort_index()
            return df
    raise FileNotFoundError(f"Could not find REFIT file for house {house_id} in {data_dir}")

def resample_and_clean(series: pd.Series, rule: str) -> pd.Series:
    # Convert to numeric, handle missing, resample (mean)
    s = pd.to_numeric(series, errors="coerce")
    s = s.resample(rule).mean()

    # Fill small gaps
    s = s.ffill().bfill()

    # Clip negative values (power should not be negative)
    s = s.clip(lower=0)
    return s

def make_supervised(values: np.ndarray, seq_len: int, horizon: int):
    X, y = [], []
    end = len(values) - seq_len - horizon + 1
    for i in range(end):
        X.append(values[i:i+seq_len])
        y.append(values[i+seq_len+horizon-1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def time_split(X, y, train_frac, val_frac, test_frac):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    # rest is test
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def prepare_federated_refit(
    data_dir: str,
    house_ids,
    target_col="Aggregate",
    resample_rule="1min",
    seq_len=60,
    horizon=1,
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
):
    federated = {}
    scalers = {}

    for hid in house_ids:
        df = load_refit_house_csv(data_dir, hid)
        if target_col not in df.columns:
            raise ValueError(f"{target_col} not found in house {hid} columns: {list(df.columns)[:10]} ...")

        s = resample_and_clean(df[target_col], resample_rule)

        # scale per-house (common in FL; keeps local distributions local)
        scaler = MinMaxScaler()
        v = scaler.fit_transform(s.values.reshape(-1, 1)).astype(np.float32).flatten()
        scalers[hid] = scaler

        X, y = make_supervised(v, seq_len=seq_len, horizon=horizon)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = time_split(X, y, train_frac, val_frac, test_frac)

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
