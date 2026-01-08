import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_model(seq_len: int):
    model = keras.Sequential([
        layers.Input(shape=(seq_len,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model
