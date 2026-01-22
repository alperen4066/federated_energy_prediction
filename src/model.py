from tensorflow import keras
from tensorflow.keras import layers

def build_model(seq_len: int, n_features: int, out_steps: int):
    """
    Seq2Seq (Encoder-Decoder) GRU
    Input:  (batch, seq_len, n_features)
    Output: (batch, out_steps, 1)
    """
    encoder_in = keras.Input(shape=(seq_len, n_features), name="encoder_in")

    # Encoder
    _, enc_state = layers.GRU(128, return_state=True, name="enc_gru")(encoder_in)

    # Decoder input is repeated context vector
    x = layers.RepeatVector(out_steps, name="repeat")(enc_state)
    x = layers.GRU(128, return_sequences=True, name="dec_gru")(x, initial_state=enc_state)
    x = layers.Dropout(0.2)(x)

    out = layers.TimeDistributed(layers.Dense(1, activation="linear"), name="y")(x)

    model = keras.Model(encoder_in, out)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model
