import os, json, time, argparse
import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import flwr as fl

# ---------- Data utils (from your notebook structure) ----------
APPLIANCE_COLS = [f"Appliance{i}" for i in range(1, 10)]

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

def load_house(hid: int, datadir: str) -> pd.DataFrame:
    fp = os.path.join(datadir, f"CLEAN_House{hid}.csv")
    df = read_csv_robust(fp)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def resample_clean(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = df.resample(rule).mean().ffill().bfill()
    df = df[df["Aggregate"] > 0]
    return df

def time_features(index: pd.DatetimeIndex) -> np.ndarray:
    hour = index.hour + index.minute / 60.0
    sinh = np.sin(2*np.pi*hour/24.0)
    cosh = np.cos(2*np.pi*hour/24.0)

    dow = index.dayofweek.astype(float)
    sind = np.sin(2*np.pi*dow/7.0)
    cosd = np.cos(2*np.pi*dow/7.0)

    weekend = (index.dayofweek >= 5).astype(float)
    return np.stack([sinh, cosh, sind, cosd, weekend], axis=1).astype(np.float32)

def make_seq2seq(multifeat: np.ndarray, seqlen: int, outsteps: int):
    X, y = [], []
    T = len(multifeat)
    end = T - seqlen - outsteps + 1
    for i in range(end):
        X.append(multifeat[i:i+seqlen, :])
        future = multifeat[i+seqlen:i+seqlen+outsteps, 0]  # Aggregate is column 0
        y.append(future.reshape(outsteps, 1))
    return np.asarray(X, np.float32), np.asarray(y, np.float32)

def split_time(X, y, trainfrac: float, valfrac: float):
    n = len(X)
    ntrain = int(n * trainfrac)
    nval = int(n * valfrac)
    return (
        X[:ntrain], y[:ntrain],
        X[ntrain:ntrain+nval], y[ntrain:ntrain+nval],
        X[ntrain+nval:], y[ntrain+nval:]
    )

def prepare_federated(datadir: str, houseids, rule, seqlen, outsteps, trainfrac, valfrac, use_appliances=True):
    federated = {}
    scalers = {}

    for hid in houseids:
        df = resample_clean(load_house(hid, datadir), rule)

        agg = df["Aggregate"].values.reshape(-1, 1).astype(np.float32)
        scaler = MinMaxScaler()
        agg_s = scaler.fit_transform(agg).astype(np.float32)
        scalers[hid] = scaler

        tf_feat = time_features(df.index)

        apps = None
        if use_appliances:
            cols = [c for c in APPLIANCE_COLS if c in df.columns]
            if cols:
                apps_raw = df[cols].values.astype(np.float32)
                apps = MinMaxScaler().fit_transform(apps_raw).astype(np.float32)

        multifeat = np.concatenate([agg_s, tf_feat] + ([] if apps is None else [apps]), axis=1)

        X, y = make_seq2seq(multifeat, seqlen, outsteps)
        Xtr, ytr, Xva, yva, Xte, yte = split_time(X, y, trainfrac, valfrac)

        federated[hid] = dict(Xtrain=Xtr, ytrain=ytr, Xval=Xva, yval=yva, Xtest=Xte, ytest=yte)

    nfeatures = next(iter(federated.values()))["Xtrain"].shape[2]
    return federated, nfeatures

# ---------- Model (from your notebook) ----------
def build_model(seqlen: int, nfeatures: int, outsteps: int):
    inp = keras.Input(shape=(seqlen, nfeatures))
    encseq = layers.GRU(128, return_sequences=True, name="enc_gru")(inp)
    encctx = layers.Lambda(lambda t: t[:, -1, :], name="enc_last")(encseq)

    x = layers.RepeatVector(outsteps, name="repeat")(encctx)
    x = layers.GRU(128, return_sequences=True, name="dec_gru")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.TimeDistributed(layers.Dense(1), name="y")(x)

    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
        run_eagerly=True,  # you used this in the notebook [file:351]
    )
    return model

def metrics_flat(y_true, y_pred):
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    return {"MAE": float(mean_absolute_error(yt, yp)), "RMSE": rmse, "R2": float(r2_score(yt, yp))}

# ---------- Flower client ----------
class EnergyClient(fl.client.NumPyClient):
    def __init__(self, data, seqlen, nfeatures, outsteps, localepochs, batchsize):
        self.data = data
        self.localepochs = localepochs
        self.batchsize = batchsize
        self.model = build_model(seqlen, nfeatures, outsteps)

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(
            self.data["Xtrain"], self.data["ytrain"],
            epochs=self.localepochs,
            batch_size=self.batchsize,
            verbose=0,
        )
        return self.model.get_weights(), len(self.data["Xtrain"]), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, mae = self.model.evaluate(self.data["Xval"], self.data["yval"], verbose=0)
        return float(loss), len(self.data["Xval"]), {"mae": float(mae)}

# store final aggregated parameters
class StoreParamsFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_parameters = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return None
        params, metrics = aggregated
        self.last_parameters = params
        return params, metrics

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datadir", type=str, default="data")
    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--num_clients", type=int, default=5)
    p.add_argument("--num_rounds", type=int, default=20)
    p.add_argument("--local_epochs", type=int, default=1)

    p.add_argument("--seqlen", type=int, default=96)
    p.add_argument("--outsteps", type=int, default=4)
    p.add_argument("--batchsize", type=int, default=256)
    p.add_argument("--resample_rule", type=str, default="15min")

    p.add_argument("--trainfrac", type=float, default=0.70)
    p.add_argument("--valfrac", type=float, default=0.15)

    # IID toggle required by your contract experiments [file:327]
    p.add_argument("--iid", type=int, default=0)

    # use specific house ids if you want
    p.add_argument("--houseids", type=str, default="1,2,3,4,5,11")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Make TF behave closer to your notebook setup [file:351]
    tf.config.run_functions_eagerly(True)

    houseids_all = [int(x.strip()) for x in args.houseids.split(",") if x.strip()]
    # choose first N houses (simple, reproducible)
    houseids = houseids_all[: args.num_clients]

    federated, nfeatures = prepare_federated(
        args.datadir, houseids, args.resample_rule,
        args.seqlen, args.outsteps,
        args.trainfrac, args.valfrac,
        use_appliances=True,
    )

    # IID vs non-IID simulation:
    # - non-IID: each client = one house (default)
    # - IID: pool all houses then randomly split into clients
    if args.iid == 1:
        Xtr = np.concatenate([d["Xtrain"] for d in federated.values()], axis=0)
        ytr = np.concatenate([d["ytrain"] for d in federated.values()], axis=0)
        Xva = np.concatenate([d["Xval"] for d in federated.values()], axis=0)
        yva = np.concatenate([d["yval"] for d in federated.values()], axis=0)
        Xte = np.concatenate([d["Xtest"] for d in federated.values()], axis=0)
        yte = np.concatenate([d["ytest"] for d in federated.values()], axis=0)

        # shuffle and split equally among clients
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(Xtr))
        Xtr, ytr = Xtr[idx], ytr[idx]

        splits = np.array_split(np.arange(len(Xtr)), args.num_clients)
        federated = {}
        for i, s in enumerate(splits):
            federated[i] = dict(
                Xtrain=Xtr[s], ytrain=ytr[s],
                Xval=Xva, yval=yva,      # shared val/test
                Xtest=Xte, ytest=yte
            )

    # Flower setup
    client_keys = list(federated.keys())

    def client_fn(cid: str):
        key = client_keys[int(cid)]
        return EnergyClient(
            data=federated[key],
            seqlen=args.seqlen,
            nfeatures=nfeatures,
            outsteps=args.outsteps,
            localepochs=args.local_epochs,
            batchsize=args.batchsize,
        ).to_client()

    strategy = StoreParamsFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=len(client_keys),
        min_evaluate_clients=len(client_keys),
        min_available_clients=len(client_keys),
    )

    t0 = time.time()
    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(client_keys),
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 1.0},  # adjust if needed
    )
    t1 = time.time()

    # Build final global model from last aggregated parameters and evaluate on pooled test
    global_model = build_model(args.seqlen, nfeatures, args.outsteps)
    if strategy.last_parameters is not None:
        weights = fl.common.parameters_to_ndarrays(strategy.last_parameters)
        global_model.set_weights(weights)

    # pooled test set
    Xte = np.concatenate([d["Xtest"] for d in federated.values()], axis=0)
    yte = np.concatenate([d["ytest"] for d in federated.values()], axis=0)

    ypred = global_model.predict(Xte, verbose=0)
    fed_metrics = metrics_flat(yte, ypred)
    fed_metrics["train_time_sec"] = float(t1 - t0)

    # Save like your current outputs style
    global_model.save(os.path.join(args.out_dir, "federated_global_model.keras"))
    with open(os.path.join(args.out_dir, "federated_metrics.json"), "w") as f:
        json.dump(fed_metrics, f, indent=2)

    np.save(os.path.join(args.out_dir, "y_pred.npy"), ypred)
    np.save(os.path.join(args.out_dir, "y_test.npy"), yte)

    # Save config for reproducibility
    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Saved to:", args.out_dir)
    print("Fed metrics:", fed_metrics)

if __name__ == "__main__":
    main()
