import os, json
import numpy as np

from src.model import build_model
from src.evaluate import regression_metrics

def load_npz_weights(npz_path: str):
    data = np.load(npz_path)
    keys = sorted(data.files, key=lambda x: int(x.split("_")[1]))
    return [data[k] for k in keys]

def evaluate_federated_global(federated: dict, out_dir: str, seq_len: int, n_features: int, out_steps: int):
    npz_path = os.path.join(out_dir, "fl_final_weights.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError("Missing fl_final_weights.npz. Run federated training first.")

    Xte = np.concatenate([d["X_test"] for d in federated.values()], axis=0)
    yte = np.concatenate([d["y_test"] for d in federated.values()], axis=0)

    model = build_model(seq_len=seq_len, n_features=n_features, out_steps=out_steps)
    model.set_weights(load_npz_weights(npz_path))

    pred = model.predict(Xte, verbose=0)

    metrics = regression_metrics(yte.reshape(-1), pred.reshape(-1))
    with open(os.path.join(out_dir, "federated_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    np.save(os.path.join(out_dir, "federated_test_pred.npy"), pred)
    np.save(os.path.join(out_dir, "federated_test_true.npy"), yte)

    return metrics
