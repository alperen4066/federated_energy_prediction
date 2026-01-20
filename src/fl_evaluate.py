import os, json
import numpy as np
from src.model import build_model
from src.evaluate import regression_metrics

def load_npz_weights(npz_path: str):
    data = np.load(npz_path)
    # arrays stored as arr_0, arr_1, ...
    keys = sorted(data.files, key=lambda x: int(x.split("_")[1]))
    return [data[k] for k in keys]

def evaluate_federated_global(federated: dict, out_dir: str):
    npz_path = os.path.join(out_dir, "fl_final_weights.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError("Missing fl_final_weights.npz. Run federated training first.")

    # pooled test set
    Xte = np.concatenate([d["X_test"] for d in federated.values()], axis=0)
    yte = np.concatenate([d["y_test"] for d in federated.values()], axis=0)

    model = build_model(seq_len=Xte.shape[1], n_features=Xte.shape[2])
    weights = load_npz_weights(npz_path)
    model.set_weights(weights)

    pred = model.predict(Xte, verbose=0).reshape(-1)
    metrics = regression_metrics(yte, pred)

    with open(os.path.join(out_dir, "federated_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    np.save(os.path.join(out_dir, "federated_test_pred.npy"), pred)
    np.save(os.path.join(out_dir, "federated_test_true.npy"), yte)

    return metrics
