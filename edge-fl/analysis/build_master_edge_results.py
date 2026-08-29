import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path("experiment_results")

EXPERIMENTS = {
    "hybrid_run_02": {
        "type": "2-client hybrid",
        "houses": [1, 2],
        "pi_house": 1,
    },
    "hybrid_run_03": {
        "type": "2-client hybrid",
        "houses": [1, 2],
        "pi_house": 1,
    },
    "hybrid_run_04": {
        "type": "2-client hybrid",
        "houses": [1, 2],
        "pi_house": 1,
    },
    "pc_control_run_01": {
        "type": "2-client PC control",
        "houses": [1, 2],
        "pi_house": None,
    },
    "hybrid_5client_run_01": {
        "type": "5-client hybrid",
        "houses": [1, 2, 3, 4, 5],
        "pi_house": 1,
    },
    "availability_4of5_run_01": {
        "type": "4-of-5 availability",
        "houses": [2, 3, 4, 5],
        "pi_house": None,
    },
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_server_log(run_name):
    path = ROOT / run_name / "server_console.txt"

    if not path.exists():
        return {}

    text = path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    time_match = re.search(
        r"Strategy execution finished in\s+([\d.]+)s",
        text,
    )

    eval_matches = re.findall(
        r"Aggregated MetricRecord: "
        r"\{[^}]*'eval-loss': ([\d.eE+-]+), "
        r"'eval-mae': ([\d.eE+-]+), "
        r"'eval-rmse': ([\d.eE+-]+), "
        r"'eval-r2': ([\d.eE+-]+)",
        text,
    )

    result = {}

    if time_match:
        result["round_time_sec"] = float(
            time_match.group(1)
        )

    if eval_matches:
        loss, mae, rmse, r2 = eval_matches[-1]

        result.update({
            "server_eval_loss": float(loss),
            "server_eval_mae": float(mae),
            "server_eval_rmse": float(rmse),
            "server_eval_r2": float(r2),
        })

    return result


client_rows = []
experiment_rows = []


for run_name, config in EXPERIMENTS.items():

    server = parse_server_log(run_name)

    client_times = []

    for house in config["houses"]:

        base = (
            ROOT
            / run_name
            / "client_results"
        )

        train_path = (
            base
            / f"{run_name}_house{house}_train.json"
        )

        eval_path = (
            base
            / f"{run_name}_house{house}_evaluate.json"
        )

        if not train_path.exists():
            print("Missing:", train_path)
            continue

        if not eval_path.exists():
            print("Missing:", eval_path)
            continue

        train = load_json(train_path)
        evaluate = load_json(eval_path)

        perf = train.get(
            "performance",
            {}
        )

        train_metrics = train.get(
            "training_metrics",
            {}
        )

        eval_metrics = evaluate.get(
            "metrics",
            {}
        )

        training_time = perf.get(
            "training_time_sec"
        )

        if training_time is not None:
            client_times.append(
                training_time
            )

        hardware = (
            "Raspberry Pi 4"
            if config["pi_house"] == house
            else "WSL Laptop"
        )

        client_rows.append({
            "experiment":
                run_name,

            "experiment_type":
                config["type"],

            "house":
                house,

            "hardware":
                hardware,

            "training_sequences":
                train.get(
                    "dataset",
                    {}
                ).get(
                    "training_sequences"
                ),

            "validation_sequences":
                train.get(
                    "dataset",
                    {}
                ).get(
                    "validation_sequences"
                ),

            "training_time_sec":
                training_time,

            "training_time_min":
                (
                    training_time / 60
                    if training_time is not None
                    else None
                ),

            "preprocessing_time_sec":
                perf.get(
                    "preprocessing_time_sec"
                ),

            "ram_before_mb":
                perf.get(
                    "ram_before_mb"
                ),

            "ram_after_mb":
                perf.get(
                    "ram_after_mb"
                ),

            "peak_ram_mb":
                perf.get(
                    "peak_process_ram_mb"
                ),

            "avg_cpu_percent":
                perf.get(
                    "avg_system_cpu_percent"
                ),

            "peak_cpu_percent":
                perf.get(
                    "peak_system_cpu_percent"
                ),

            "temperature_before_c":
                perf.get(
                    "temperature_before_c"
                ),

            "temperature_after_c":
                perf.get(
                    "temperature_after_c"
                ),

            "max_temperature_c":
                perf.get(
                    "max_temperature_c"
                ),

            "network_sent_mb":
                perf.get(
                    "network_mb_sent"
                ),

            "network_received_mb":
                perf.get(
                    "network_mb_received"
                ),

            "model_payload_mb":
                perf.get(
                    "model_payload_mb"
                ),

            "train_loss":
                train_metrics.get(
                    "loss"
                ),

            "train_mae":
                train_metrics.get(
                    "mae"
                ),

            "eval_mae":
                eval_metrics.get(
                    "mae"
                ),

            "eval_rmse":
                eval_metrics.get(
                    "rmse"
                ),

            "eval_r2":
                eval_metrics.get(
                    "r2"
                ),

            "round_time_sec":
                server.get(
                    "round_time_sec"
                ),
        })

    experiment_rows.append({
        "experiment":
            run_name,

        "experiment_type":
            config["type"],

        "clients":
            len(config["houses"]),

        "pi_participating":
            config["pi_house"] is not None,

        "round_time_sec":
            server.get(
                "round_time_sec"
            ),

        "round_time_min":
            (
                server.get(
                    "round_time_sec"
                ) / 60
                if server.get(
                    "round_time_sec"
                ) is not None
                else None
            ),

        "slowest_client_training_sec":
            max(client_times)
            if client_times
            else None,

        "fastest_client_training_sec":
            min(client_times)
            if client_times
            else None,

        "server_eval_mae":
            server.get(
                "server_eval_mae"
            ),

        "server_eval_rmse":
            server.get(
                "server_eval_rmse"
            ),

        "server_eval_r2":
            server.get(
                "server_eval_r2"
            ),
    })


client_df = pd.DataFrame(
    client_rows
)

experiment_df = pd.DataFrame(
    experiment_rows
)


client_output = Path(
    "analysis/master_edge_client_results.csv"
)

experiment_output = Path(
    "analysis/master_edge_experiments.csv"
)


client_df.to_csv(
    client_output,
    index=False,
)

experiment_df.to_csv(
    experiment_output,
    index=False,
)


pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.width",
    220,
)


print()
print("=" * 110)
print("EDGE EXPERIMENT SUMMARY")
print("=" * 110)
print()

print(
    experiment_df.to_string(
        index=False
    )
)


print()
print("=" * 110)
print("RASPBERRY PI RESULTS")
print("=" * 110)
print()

pi = client_df[
    client_df["hardware"]
    == "Raspberry Pi 4"
]

print(
    pi[
        [
            "experiment",
            "training_time_min",
            "peak_ram_mb",
            "avg_cpu_percent",
            "max_temperature_c",
            "eval_mae",
            "eval_rmse",
            "eval_r2",
        ]
    ].to_string(
        index=False
    )
)


print()
print("Saved:")
print(client_output)
print(experiment_output)
