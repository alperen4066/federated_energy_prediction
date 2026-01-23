import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

APPLIANCE_COLS = [f"Appliance{i}" for i in range(1, 10)]
FEATURE_COLS = ["Aggregate"] + APPLIANCE_COLS

RESAMPLE_RULE = "15min"

SCALER_DIR = "scalers"
CENTRAL_AGG_SCALER = os.path.join(SCALER_DIR, "central_agg_scaler.joblib")
CENTRAL_APP_SCALER = os.path.join(SCALER_DIR, "central_app_scaler.joblib")
FED_AGG_SCALER = os.path.join(SCALER_DIR, "fed_agg_scaler.joblib")
FED_APP_SCALER = os.path.join(SCALER_DIR, "fed_app_scaler.joblib")


def read_csv_robust(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        col = df.columns[0]
        if df[col].astype(str).str.contains(",").any():
            expanded = df[col].astype(str).str.split(",", expand=True)
            firstrow = expanded.iloc[0].tolist()
            if "Time" in firstrow and "Aggregate" in firstrow:
                expanded.columns = [str(x).strip() for x in firstrow]
                expanded = expanded.iloc[1:].reset_index(drop=True)
                df = expanded
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_house_csv(path: str) -> pd.DataFrame:
    df = read_csv_robust(path)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df[FEATURE_COLS].astype(np.float32)
    df = df.resample(RESAMPLE_RULE).mean().ffill().bfill()
    df = df[df["Aggregate"] >= 0]
    for c in APPLIANCE_COLS:
        df[c] = df[c].clip(lower=0)
    return df


def fit_global_scalers(paths):
    all_agg = []
    all_apps = []

    for p in paths:
        df = load_house_csv(p)
        all_agg.append(df[["Aggregate"]].values.astype(np.float32))
        all_apps.append(df[APPLIANCE_COLS].values.astype(np.float32))

    all_agg = np.vstack(all_agg)
    all_apps = np.vstack(all_apps)

    agg_scaler = MinMaxScaler().fit(all_agg)
    app_scaler = MinMaxScaler().fit(all_apps)
    return agg_scaler, app_scaler


def main():
    # edit these to match your dataset filenames
    datadir = "data"
    house_ids = [1, 2, 3, 4, 5, 11]  # same as your typical training list [file:468]

    paths = [os.path.join(datadir, f"CLEAN_House{hid}.csv") for hid in house_ids]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing data file: {p}")

    os.makedirs(SCALER_DIR, exist_ok=True)

    agg_scaler, app_scaler = fit_global_scalers(paths)

    # Write both "fed" and "central" scalers (same global scaling = consistent inference)
    joblib.dump(agg_scaler, FED_AGG_SCALER)
    joblib.dump(app_scaler, FED_APP_SCALER)
    joblib.dump(agg_scaler, CENTRAL_AGG_SCALER)
    joblib.dump(app_scaler, CENTRAL_APP_SCALER)

    print("Saved scalers to:", SCALER_DIR)
    print(" -", FED_AGG_SCALER)
    print(" -", FED_APP_SCALER)
    print(" -", CENTRAL_AGG_SCALER)
    print(" -", CENTRAL_APP_SCALER)


if __name__ == "__main__":
    main()
