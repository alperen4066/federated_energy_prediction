import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from sklearn.metrics import r2_score

from tensorflow import keras

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)

from flwr.clientapp import ClientApp

from .task import (
    build_model,
    prepare_house,
)


app = ClientApp()


# ============================================================
# HARDWARE / DEVICE HELPERS
# ============================================================

def get_temperature():
    """
    Read Raspberry Pi CPU temperature.

    On WSL/laptop this path normally does not exist,
    so -1.0 is returned.
    """
    try:
        with open(
            "/sys/class/thermal/thermal_zone0/temp",
            "r",
        ) as file:
            return float(file.read()) / 1000.0

    except Exception:
        return -1.0


def get_results_directory(context: Context) -> Path:
    """
    Get local output directory from node configuration.

    Example:
        results-dir=/home/alp/.../edge_results/federated
    """

    results_dir = str(
        context.node_config.get(
            "results-dir",
            "./client_results",
        )
    )

    path = Path(results_dir)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def get_experiment_id(context: Context) -> str:
    """
    Get experiment identifier.

    Example:
        experiment-id=hybrid_run_02
    """

    return str(
        context.node_config.get(
            "experiment-id",
            "experiment",
        )
    )


def save_json(path: Path, data: dict):
    """
    Save local experiment information as JSON.
    """

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
        )


# ============================================================
# TRAIN
# ============================================================

@app.train()
def train(
    msg: Message,
    context: Context,
):
    """
    Receive global model weights from Flower,
    train locally using one household,
    and return updated model weights.

    Raw household data never leaves this client.
    """

    keras.backend.clear_session()

    # --------------------------------------------------------
    # CLIENT CONFIGURATION
    # --------------------------------------------------------

    dataset_path = str(
        context.node_config[
            "dataset-path"
        ]
    )

    house_id = int(
        context.node_config[
            "house-id"
        ]
    )

    experiment_id = (
        get_experiment_id(context)
    )

    results_dir = (
        get_results_directory(context)
    )

    print()
    print("=" * 60)
    print(
        f"CLIENT HOUSE {house_id} - TRAIN"
    )
    print("=" * 60)

    print(
        "Experiment:",
        experiment_id,
    )

    print(
        "Dataset:",
        dataset_path,
    )

    # --------------------------------------------------------
    # PREPROCESS LOCAL HOUSEHOLD DATA
    # --------------------------------------------------------

    preprocessing_start = (
        time.perf_counter()
    )

    data = prepare_house(
        dataset_path
    )

    preprocessing_time = (
        time.perf_counter()
        - preprocessing_start
    )

    print(
        "Training shape:",
        data["Xtrain"].shape,
    )

    print(
        "Validation shape:",
        data["Xval"].shape,
    )

    print(
        "Test shape:",
        data["Xtest"].shape,
    )

    print(
        "Preprocessing seconds:",
        round(
            preprocessing_time,
            2,
        ),
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    learning_rate = float(
        context.run_config[
            "learning-rate"
        ]
    )

    local_epochs = int(
        context.run_config[
            "local-epochs"
        ]
    )

    batch_size = int(
        context.run_config[
            "batch-size"
        ]
    )

    model = build_model(
        learning_rate=learning_rate
    )

    # --------------------------------------------------------
    # LOAD GLOBAL MODEL PARAMETERS
    # --------------------------------------------------------

    model.set_weights(
        msg.content[
            "arrays"
        ].to_numpy_ndarrays()
    )

    process = psutil.Process(
        os.getpid()
    )

    ram_before_mb = (
        process
        .memory_info()
        .rss
        / 1024**2
    )

    temperature_before_c = (
        get_temperature()
    )

    # --------------------------------------------------------
    # LOCAL TRAINING
    # --------------------------------------------------------

    training_start = (
        time.perf_counter()
    )

    history = model.fit(
        data["Xtrain"],
        data["ytrain"],
        epochs=local_epochs,
        batch_size=batch_size,
        verbose=1,
    )

    training_time_sec = (
        time.perf_counter()
        - training_start
    )

    ram_after_mb = (
        process
        .memory_info()
        .rss
        / 1024**2
    )

    temperature_after_c = (
        get_temperature()
    )

    # --------------------------------------------------------
    # MODEL PAYLOAD SIZE
    # --------------------------------------------------------

    weights = model.get_weights()

    model_payload_bytes = sum(
        weight.nbytes
        for weight in weights
    )

    model_payload_mb = (
        model_payload_bytes
        / 1024**2
    )

    # --------------------------------------------------------
    # FLOWER METRICS
    # --------------------------------------------------------

    metrics = {
        "num-examples":
            int(
                len(
                    data["Xtrain"]
                )
            ),

        "house-id":
            int(house_id),

        "train-loss":
            float(
                history.history[
                    "loss"
                ][-1]
            ),

        "train-mae":
            float(
                history.history[
                    "mae"
                ][-1]
            ),

        "training-time-sec":
            float(
                training_time_sec
            ),

        "preprocessing-time-sec":
            float(
                preprocessing_time
            ),

        "ram-before-mb":
            float(
                ram_before_mb
            ),

        "ram-after-mb":
            float(
                ram_after_mb
            ),

        "temperature-before-c":
            float(
                temperature_before_c
            ),

        "temperature-after-c":
            float(
                temperature_after_c
            ),

        "model-payload-mb":
            float(
                model_payload_mb
            ),
    }

    # --------------------------------------------------------
    # SAVE REAL CLIENT-SPECIFIC RESULTS LOCALLY
    # --------------------------------------------------------

    local_result = {
        "experiment_id":
            experiment_id,

        "timestamp":
            datetime.now().isoformat(),

        "phase":
            "train",

        "house_id":
            house_id,

        "dataset_path":
            dataset_path,

        "device": {
            "hostname":
                os.uname().nodename
                if hasattr(
                    os,
                    "uname",
                )
                else "unknown",

            "temperature_supported":
                temperature_before_c
                >= 0,
        },

        "configuration": {
            "local_epochs":
                local_epochs,

            "batch_size":
                batch_size,

            "learning_rate":
                learning_rate,

            "model_parameters":
                int(
                    model.count_params()
                ),
        },

        "dataset": {
            "training_sequences":
                int(
                    len(
                        data["Xtrain"]
                    )
                ),

            "validation_sequences":
                int(
                    len(
                        data["Xval"]
                    )
                ),

            "test_sequences":
                int(
                    len(
                        data["Xtest"]
                    )
                ),

            "features":
                int(
                    data["nfeatures"]
                ),
        },

        "performance": {
            "preprocessing_time_sec":
                float(
                    preprocessing_time
                ),

            "training_time_sec":
                float(
                    training_time_sec
                ),

            "ram_before_mb":
                float(
                    ram_before_mb
                ),

            "ram_after_mb":
                float(
                    ram_after_mb
                ),

            "temperature_before_c":
                float(
                    temperature_before_c
                ),

            "temperature_after_c":
                float(
                    temperature_after_c
                ),

            "model_payload_mb":
                float(
                    model_payload_mb
                ),
        },

        "training_metrics": {
            "loss":
                float(
                    history.history[
                        "loss"
                    ][-1]
                ),

            "mae":
                float(
                    history.history[
                        "mae"
                    ][-1]
                ),
        },
    }

    train_output_file = (
        results_dir
        / (
            f"{experiment_id}"
            f"_house{house_id}"
            "_train.json"
        )
    )

    save_json(
        train_output_file,
        local_result,
    )

    # --------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        f"HOUSE {house_id} "
        "LOCAL TRAINING COMPLETE"
    )
    print("=" * 60)

    print(
        "Training seconds:",
        round(
            training_time_sec,
            2,
        ),
    )

    print(
        "Training minutes:",
        round(
            training_time_sec
            / 60.0,
            2,
        ),
    )

    print(
        "Training loss:",
        round(
            metrics[
                "train-loss"
            ],
            6,
        ),
    )

    print(
        "Training MAE:",
        round(
            metrics[
                "train-mae"
            ],
            6,
        ),
    )

    print(
        "RAM before MB:",
        round(
            ram_before_mb,
            2,
        ),
    )

    print(
        "RAM after MB:",
        round(
            ram_after_mb,
            2,
        ),
    )

    print(
        "Temperature before C:",
        round(
            temperature_before_c,
            2,
        ),
    )

    print(
        "Temperature after C:",
        round(
            temperature_after_c,
            2,
        ),
    )

    print(
        "Model payload MB:",
        round(
            model_payload_mb,
            3,
        ),
    )

    print(
        "Local metrics saved:",
        train_output_file,
    )

    # --------------------------------------------------------
    # RETURN UPDATED MODEL TO FLOWER
    # --------------------------------------------------------

    content = RecordDict({
        "arrays":
            ArrayRecord(weights),

        "metrics":
            MetricRecord(metrics),
    })

    return Message(
        content=content,
        reply_to=msg,
    )


# ============================================================
# EVALUATE
# ============================================================

@app.evaluate()
def evaluate(
    msg: Message,
    context: Context,
):
    """
    Evaluate the aggregated global model locally.

    Calculates:
        MSE / loss
        MAE
        RMSE
        R²
    """

    keras.backend.clear_session()

    # --------------------------------------------------------
    # CLIENT CONFIGURATION
    # --------------------------------------------------------

    dataset_path = str(
        context.node_config[
            "dataset-path"
        ]
    )

    house_id = int(
        context.node_config[
            "house-id"
        ]
    )

    experiment_id = (
        get_experiment_id(context)
    )

    results_dir = (
        get_results_directory(context)
    )

    batch_size = int(
        context.run_config[
            "batch-size"
        ]
    )

    learning_rate = float(
        context.run_config[
            "learning-rate"
        ]
    )

    print()
    print("=" * 60)
    print(
        f"CLIENT HOUSE {house_id} "
        "- EVALUATE GLOBAL MODEL"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # LOCAL DATA
    # --------------------------------------------------------

    preprocessing_start = (
        time.perf_counter()
    )

    data = prepare_house(
        dataset_path
    )

    preprocessing_time = (
        time.perf_counter()
        - preprocessing_start
    )

    # --------------------------------------------------------
    # BUILD MODEL AND LOAD AGGREGATED GLOBAL WEIGHTS
    # --------------------------------------------------------

    model = build_model(
        learning_rate=learning_rate
    )

    model.set_weights(
        msg.content[
            "arrays"
        ].to_numpy_ndarrays()
    )

    # --------------------------------------------------------
    # PREDICT LOCALLY
    # --------------------------------------------------------

    evaluation_start = (
        time.perf_counter()
    )

    predictions = model.predict(
        data["Xval"],
        batch_size=batch_size,
        verbose=0,
    )

    evaluation_time_sec = (
        time.perf_counter()
        - evaluation_start
    )

    y_true = (
        data["yval"]
        .astype(
            np.float64
        )
    )

    y_pred = (
        predictions
        .astype(
            np.float64
        )
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    errors = (
        y_true
        - y_pred
    )

    mse = float(
        np.mean(
            np.square(
                errors
            )
        )
    )

    mae = float(
        np.mean(
            np.abs(
                errors
            )
        )
    )

    rmse = float(
        np.sqrt(
            mse
        )
    )

    r2 = float(
        r2_score(
            y_true.reshape(-1),
            y_pred.reshape(-1),
        )
    )

    metrics = {
        "num-examples":
            int(
                len(
                    data["Xval"]
                )
            ),

        "house-id":
            int(house_id),

        "eval-loss":
            mse,

        "eval-mae":
            mae,

        "eval-rmse":
            rmse,

        "eval-r2":
            r2,
    }

    # --------------------------------------------------------
    # SAVE CLIENT-SPECIFIC EVALUATION
    # --------------------------------------------------------

    evaluation_result = {
        "experiment_id":
            experiment_id,

        "timestamp":
            datetime.now().isoformat(),

        "phase":
            "evaluate",

        "house_id":
            house_id,

        "dataset_path":
            dataset_path,

        "evaluation_sequences":
            int(
                len(
                    data["Xval"]
                )
            ),

        "performance": {
            "preprocessing_time_sec":
                float(
                    preprocessing_time
                ),

            "evaluation_time_sec":
                float(
                    evaluation_time_sec
                ),

            "temperature_c":
                float(
                    get_temperature()
                ),
        },

        "metrics": {
            "mse":
                mse,

            "mae":
                mae,

            "rmse":
                rmse,

            "r2":
                r2,
        },
    }

    evaluation_output_file = (
        results_dir
        / (
            f"{experiment_id}"
            f"_house{house_id}"
            "_evaluate.json"
        )
    )

    save_json(
        evaluation_output_file,
        evaluation_result,
    )

    # --------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------

    print()
    print(
        f"HOUSE {house_id} "
        "GLOBAL MODEL EVALUATION"
    )

    print(
        "MAE :",
        round(
            mae,
            6,
        ),
    )

    print(
        "RMSE:",
        round(
            rmse,
            6,
        ),
    )

    print(
        "R2  :",
        round(
            r2,
            6,
        ),
    )

    print(
        "Evaluation seconds:",
        round(
            evaluation_time_sec,
            2,
        ),
    )

    print(
        "Local evaluation saved:",
        evaluation_output_file,
    )

    # --------------------------------------------------------
    # RETURN EVALUATION TO FLOWER
    # --------------------------------------------------------

    content = RecordDict({
        "metrics":
            MetricRecord(metrics)
    })

    return Message(
        content=content,
        reply_to=msg,
    )
