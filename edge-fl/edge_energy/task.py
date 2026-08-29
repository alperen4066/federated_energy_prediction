import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from tensorflow import keras
from tensorflow.keras import layers


APPLIANCE_COLS = [
    f"Appliance{i}"
    for i in range(1, 10)
]


def read_csv_robust(path):
    """Read the REFIT household CSV."""
    df = pd.read_csv(path)
    df.columns = [
        str(c).strip()
        for c in df.columns
    ]
    return df


def load_house_file(path):
    """Load one household from its local CSV file."""
    df = read_csv_robust(path)

    df["Time"] = pd.to_datetime(
        df["Time"],
        errors="coerce",
    )

    df = (
        df
        .dropna(subset=["Time"])
        .set_index("Time")
        .sort_index()
    )

    for col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    return df


def resample_clean(df, rule="15min"):
    """Resample exactly like the existing project."""
    df = (
        df
        .resample(rule)
        .mean()
        .ffill()
        .bfill()
    )

    df = df[
        df["Aggregate"] > 0
    ]

    return df


def time_features(index):
    """Create the five temporal features."""
    hour = (
        index.hour
        + index.minute / 60.0
    )

    sin_hour = np.sin(
        2 * np.pi * hour / 24.0
    )

    cos_hour = np.cos(
        2 * np.pi * hour / 24.0
    )

    dow = index.dayofweek.astype(float)

    sin_day = np.sin(
        2 * np.pi * dow / 7.0
    )

    cos_day = np.cos(
        2 * np.pi * dow / 7.0
    )

    weekend = (
        index.dayofweek >= 5
    ).astype(float)

    return np.stack(
        [
            sin_hour,
            cos_hour,
            sin_day,
            cos_day,
            weekend,
        ],
        axis=1,
    ).astype(np.float32)


def make_seq2seq(
    multifeat,
    seqlen=96,
    outsteps=4,
):
    """Create 96-step inputs and 4-step targets."""
    X = []
    y = []

    total = len(multifeat)

    end = (
        total
        - seqlen
        - outsteps
        + 1
    )

    for i in range(end):
        X.append(
            multifeat[
                i:i + seqlen,
                :
            ]
        )

        future = multifeat[
            i + seqlen:
            i + seqlen + outsteps,
            0
        ]

        y.append(
            future.reshape(
                outsteps,
                1,
            )
        )

    return (
        np.asarray(
            X,
            dtype=np.float32,
        ),
        np.asarray(
            y,
            dtype=np.float32,
        ),
    )


def split_time(
    X,
    y,
    trainfrac=0.70,
    valfrac=0.15,
):
    """Chronological 70/15/15 split."""
    n = len(X)

    ntrain = int(
        n * trainfrac
    )

    nval = int(
        n * valfrac
    )

    return (
        X[:ntrain],
        y[:ntrain],

        X[
            ntrain:
            ntrain + nval
        ],
        y[
            ntrain:
            ntrain + nval
        ],

        X[
            ntrain + nval:
        ],
        y[
            ntrain + nval:
        ],
    )


def prepare_house(
    path,
    rule="15min",
    seqlen=96,
    outsteps=4,
    trainfrac=0.70,
    valfrac=0.15,
):
    """Prepare one household entirely on its local device."""

    df = load_house_file(path)

    df = resample_clean(
        df,
        rule,
    )

    # Aggregate scaling
    aggregate = (
        df["Aggregate"]
        .values
        .reshape(-1, 1)
        .astype(np.float32)
    )

    aggregate_scaler = (
        MinMaxScaler()
    )

    aggregate_scaled = (
        aggregate_scaler
        .fit_transform(aggregate)
        .astype(np.float32)
    )

    # Five time features
    temporal = time_features(
        df.index
    )

    # Appliance features
    appliance_cols = [
        col
        for col in APPLIANCE_COLS
        if col in df.columns
    ]

    appliances_raw = (
        df[appliance_cols]
        .values
        .astype(np.float32)
    )

    appliance_scaled = (
        MinMaxScaler()
        .fit_transform(
            appliances_raw
        )
        .astype(np.float32)
    )

    # 1 Aggregate
    # + 5 time features
    # + 9 appliances
    # = 15 features
    multifeat = np.concatenate(
        [
            aggregate_scaled,
            temporal,
            appliance_scaled,
        ],
        axis=1,
    )

    X, y = make_seq2seq(
        multifeat,
        seqlen,
        outsteps,
    )

    (
        Xtrain,
        ytrain,
        Xval,
        yval,
        Xtest,
        ytest,
    ) = split_time(
        X,
        y,
        trainfrac,
        valfrac,
    )

    return {
        "Xtrain": Xtrain,
        "ytrain": ytrain,
        "Xval": Xval,
        "yval": yval,
        "Xtest": Xtest,
        "ytest": ytest,
        "nfeatures": multifeat.shape[1],
    }


def build_model(
    seqlen=96,
    nfeatures=15,
    outsteps=4,
    learning_rate=0.001,
):
    """Build the GRU encoder-decoder used by the project."""

    inputs = keras.Input(
        shape=(
            seqlen,
            nfeatures,
        )
    )

    encoder_sequence = layers.GRU(
        128,
        return_sequences=True,
        name="enc_gru",
    )(inputs)

    encoder_context = layers.Lambda(
        lambda tensor:
        tensor[:, -1, :],
        name="enc_last",
    )(encoder_sequence)

    x = layers.RepeatVector(
        outsteps,
        name="repeat",
    )(encoder_context)

    x = layers.GRU(
        128,
        return_sequences=True,
        name="dec_gru",
    )(x)

    x = layers.Dropout(
        0.2
    )(x)

    outputs = layers.TimeDistributed(
        layers.Dense(1),
        name="y",
    )(x)

    model = keras.Model(
        inputs,
        outputs,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate
        ),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(
                name="mae"
            )
        ],
        run_eagerly=True,
    )

    return model
