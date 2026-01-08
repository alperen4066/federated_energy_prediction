import os, json
import numpy as np
from .model import build_model
from .evaluate import regression_metrics

def train_centralized(centralized, out_dir: str, epochs=20, batch_size=64):
    os.makedirs(out_dir, exist_ok=True)

    Xtr, ytr = centralized["X_train"], centralized["y_train"]
    Xva, yva = centralized["X_val"], centralized["y_val"]
    Xte, yte = centralized["X_test"], centralized["y_test"]

    model = build_model(seq_len=Xtr.shape[1])
    hist = model.fit(
        Xtr, ytr,
        validation_data=(Xva, yva),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    pred = model.predict(Xte, verbose=0).reshape(-1)
    metrics = regression_metrics(yte, pred)

    model.save(os.path.join(out_dir, "centralized_model.keras"))
    with open(os.path.join(out_dir, "centralized_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, "centralized_history.json"), "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in hist.history.items()}, f, indent=2)

    return metrics
