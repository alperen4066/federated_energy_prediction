import os, json
import numpy as np
from tensorflow import keras

from src.model import build_model
from src.evaluate import regression_metrics

def train_centralized(centralized, out_dir: str, seq_len: int, n_features: int, out_steps: int, epochs=60, batch_size=128):
    os.makedirs(out_dir, exist_ok=True)

    Xtr, ytr = centralized["X_train"], centralized["y_train"]
    Xva, yva = centralized["X_val"], centralized["y_val"]
    Xte, yte = centralized["X_test"], centralized["y_test"]

    model = build_model(seq_len=seq_len, n_features=n_features, out_steps=out_steps)

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    hist = model.fit(
        Xtr, ytr,
        validation_data=(Xva, yva),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        callbacks=callbacks,
    )

    pred = model.predict(Xte, verbose=0)  # (N,out_steps,1)

    # Evaluate across all steps by flattening
    metrics = regression_metrics(yte.reshape(-1), pred.reshape(-1))

    model.save(os.path.join(out_dir, "centralized_model.keras"))
    with open(os.path.join(out_dir, "centralized_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, "centralized_history.json"), "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in hist.history.items()}, f, indent=2)

    np.save(os.path.join(out_dir, "centralized_test_pred.npy"), pred)
    np.save(os.path.join(out_dir, "centralized_test_true.npy"), yte)

    return metrics
