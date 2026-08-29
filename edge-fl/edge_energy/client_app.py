import json
import os
import time
import threading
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
# GENERAL HELPERS
# ============================================================

def get_temperature():
    """
    Raspberry Pi CPU temperature in Celsius.

    WSL normally does not expose this path,
    therefore -1.0 is returned there.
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
    path = Path(
        str(
            context.node_config.get(
                "results-dir",
                "./client_results",
            )
        )
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def get_experiment_id(context: Context) -> str:
    return str(
        context.node_config.get(
            "experiment-id",
            "experiment",
        )
    )


def save_json(path: Path, data: dict):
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
# LIVE HARDWARE TELEMETRY
# ============================================================

class TelemetryMonitor:
    """
    Samples hardware/resource information once per second
    during local model training.
    """

    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()

        self.process = psutil.Process(
            os.getpid()
        )

        self.thread = None

        self.network_before = None
        self.network_after = None


    def _sample_loop(self):

        # Prime psutil CPU counters.
        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)

        while not self.stop_event.is_set():

            try:
                process_ram_mb = (
                    self.process
                    .memory_info()
                    .rss
                    / 1024**2
                )

                process_cpu = (
                    self.process
                    .cpu_percent(
                        interval=None
                    )
                )

                system_cpu = (
                    psutil.cpu_percent(
                        interval=None
                    )
                )

                system_ram = (
                    psutil.virtual_memory()
                )

                temperature = (
                    get_temperature()
                )

                self.samples.append({
                    "timestamp":
                        datetime.now().isoformat(),

                    "process_cpu_percent":
                        float(process_cpu),

                    "system_cpu_percent":
                        float(system_cpu),

                    "process_ram_mb":
                        float(process_ram_mb),

                    "system_ram_percent":
                        float(
                            system_ram.percent
                        ),

                    "temperature_c":
                        float(temperature),
                })

            except Exception as error:

                self.samples.append({
                    "timestamp":
                        datetime.now().isoformat(),

                    "telemetry_error":
                        str(error),
                })

            self.stop_event.wait(1.0)


    def start(self):

        self.network_before = (
            psutil.net_io_counters()
        )

        self.thread = threading.Thread(
            target=self._sample_loop,
            daemon=True,
        )

        self.thread.start()


    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(
                timeout=3
            )

        self.network_after = (
            psutil.net_io_counters()
        )


    def summary(self):

        valid = [
            sample
            for sample in self.samples
            if "process_ram_mb" in sample
        ]

        if not valid:
            return {
                "samples": 0,
                "avg_process_cpu_percent": -1.0,
                "peak_process_cpu_percent": -1.0,
                "avg_system_cpu_percent": -1.0,
                "peak_system_cpu_percent": -1.0,
                "avg_process_ram_mb": -1.0,
                "peak_process_ram_mb": -1.0,
                "avg_temperature_c": -1.0,
                "max_temperature_c": -1.0,
                "network_bytes_sent": -1,
                "network_bytes_received": -1,
                "network_mb_sent": -1.0,
                "network_mb_received": -1.0,
            }

        process_cpu = [
            x["process_cpu_percent"]
            for x in valid
        ]

        system_cpu = [
            x["system_cpu_percent"]
            for x in valid
        ]

        ram = [
            x["process_ram_mb"]
            for x in valid
        ]

        temperatures = [
            x["temperature_c"]
            for x in valid
            if x["temperature_c"] >= 0
        ]

        if (
            self.network_before is not None
            and self.network_after is not None
        ):

            bytes_sent = (
                self.network_after.bytes_sent
                - self.network_before.bytes_sent
            )

            bytes_received = (
                self.network_after.bytes_recv
                - self.network_before.bytes_recv
            )

        else:
            bytes_sent = -1
            bytes_received = -1

        return {
            "samples":
                len(valid),

            "avg_process_cpu_percent":
                float(
                    np.mean(process_cpu)
                ),

            "peak_process_cpu_percent":
                float(
                    np.max(process_cpu)
                ),

            "avg_system_cpu_percent":
                float(
                    np.mean(system_cpu)
                ),

            "peak_system_cpu_percent":
                float(
                    np.max(system_cpu)
                ),

            "avg_process_ram_mb":
                float(
                    np.mean(ram)
                ),

            "peak_process_ram_mb":
                float(
                    np.max(ram)
                ),

            "avg_temperature_c":
                float(
                    np.mean(temperatures)
                )
                if temperatures
                else -1.0,

            "max_temperature_c":
                float(
                    np.max(temperatures)
                )
                if temperatures
                else -1.0,

            "network_bytes_sent":
                int(bytes_sent),

            "network_bytes_received":
                int(bytes_received),

            "network_mb_sent":
                float(
                    bytes_sent / 1024**2
                )
                if bytes_sent >= 0
                else -1.0,

            "network_mb_received":
                float(
                    bytes_received / 1024**2
                )
                if bytes_received >= 0
                else -1.0,
        }


# ============================================================
# TRAIN
# ============================================================

@app.train()
def train(
    msg: Message,
    context: Context,
):

    keras.backend.clear_session()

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
    # PREPROCESSING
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
    # MODEL
    # --------------------------------------------------------

    model = build_model(
        learning_rate=learning_rate
    )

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
    # START TELEMETRY
    # --------------------------------------------------------

    telemetry = TelemetryMonitor()

    telemetry.start()

    training_start = (
        time.perf_counter()
    )

    # --------------------------------------------------------
    # LOCAL TRAINING
    # --------------------------------------------------------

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

    telemetry.stop()

    telemetry_summary = (
        telemetry.summary()
    )

    # --------------------------------------------------------
    # AFTER TRAINING
    # --------------------------------------------------------

    ram_after_mb = (
        process
        .memory_info()
        .rss
        / 1024**2
    )

    temperature_after_c = (
        get_temperature()
    )

    weights = (
        model.get_weights()
    )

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

        "peak-ram-mb":
            float(
                telemetry_summary[
                    "peak_process_ram_mb"
                ]
            ),

        "temperature-before-c":
            float(
                temperature_before_c
            ),

        "temperature-after-c":
            float(
                temperature_after_c
            ),

        "max-temperature-c":
            float(
                telemetry_summary[
                    "max_temperature_c"
                ]
            ),

        "model-payload-mb":
            float(
                model_payload_mb
            ),
    }

    # --------------------------------------------------------
    # SAVE TRAIN RESULT
    # --------------------------------------------------------

    result = {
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
                temperature_before_c >= 0,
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
                    data[
                        "nfeatures"
                    ]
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

            **telemetry_summary,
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

    output_file = (
        results_dir
        / (
            f"{experiment_id}"
            f"_house{house_id}"
            "_train.json"
        )
    )

    save_json(
        output_file,
        result,
    )

    # Save complete second-by-second telemetry too.
    telemetry_file = (
        results_dir
        / (
            f"{experiment_id}"
            f"_house{house_id}"
            "_telemetry.json"
        )
    )

    save_json(
        telemetry_file,
        {
            "experiment_id":
                experiment_id,

            "house_id":
                house_id,

            "samples":
                telemetry.samples,
        },
    )

    print()
    print("=" * 60)
    print(
        f"HOUSE {house_id} "
        "LOCAL TRAINING COMPLETE"
    )
    print("=" * 60)

    print(
        "Training minutes:",
        round(
            training_time_sec / 60,
            2,
        ),
    )

    print(
        "Peak RAM MB:",
        round(
            telemetry_summary[
                "peak_process_ram_mb"
            ],
            2,
        ),
    )

    print(
        "Average CPU %:",
        round(
            telemetry_summary[
                "avg_system_cpu_percent"
            ],
            2,
        ),
    )

    print(
        "Peak CPU %:",
        round(
            telemetry_summary[
                "peak_system_cpu_percent"
            ],
            2,
        ),
    )

    print(
        "Max temperature C:",
        round(
            telemetry_summary[
                "max_temperature_c"
            ],
            2,
        ),
    )

    print(
        "Network sent MB:",
        round(
            telemetry_summary[
                "network_mb_sent"
            ],
            3,
        ),
    )

    print(
        "Network received MB:",
        round(
            telemetry_summary[
                "network_mb_received"
            ],
            3,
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
        "Local metrics saved:",
        output_file,
    )

    print(
        "Telemetry saved:",
        telemetry_file,
    )

    # --------------------------------------------------------
    # RETURN MODEL UPDATE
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
# EVALUATE GLOBAL MODEL
# ============================================================

@app.evaluate()
def evaluate(
    msg: Message,
    context: Context,
):

    keras.backend.clear_session()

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

    model = build_model(
        learning_rate=learning_rate
    )

    model.set_weights(
        msg.content[
            "arrays"
        ].to_numpy_ndarrays()
    )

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
        .astype(np.float64)
    )

    y_pred = (
        predictions
        .astype(np.float64)
    )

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

    output_file = (
        results_dir
        / (
            f"{experiment_id}"
            f"_house{house_id}"
            "_evaluate.json"
        )
    )

    save_json(
        output_file,
        evaluation_result,
    )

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
        "Evaluation saved:",
        output_file,
    )

    content = RecordDict({
        "metrics":
            MetricRecord(metrics)
    })

    return Message(
        content=content,
        reply_to=msg,
    )
