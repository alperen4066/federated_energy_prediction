from tensorflow import keras
from tensorflow.keras import layers

def build_model(seq_len: int, n_features: int = 1):
    """
    Input shape: (seq_len, n_features)
    n_features=1 -> only Aggregate history
    n_features=3 -> Aggregate + sin_hour + cos_hour (example)
    """
    inp = keras.Input(shape=(seq_len, n_features))
    x = layers.GRU(64, return_sequences=True)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.GRU(32)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="linear")(x)

    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model
