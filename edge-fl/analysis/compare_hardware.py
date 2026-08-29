import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path("experiment_results")

HYBRID_RUNS = [
    "hybrid_run_02",
    "hybrid_run_03",
    "hybrid_run_04",
]

CONTROL_RUN = "pc_control_run_01"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_round_time(run_name):
    path = ROOT / run_name / "server_console.txt"

    if not path.exists():
        return None

    text = path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    match = re.search(
        r"Strategy execution finished in\s+([\d.]+)s",
        text,
    )

    if match:
        return float(match.group(1))

    return None


def load_client(run_name, house_id):
    base = (
        ROOT
        / run_name
        / "client_results"
    )

    train = load_json(
        base
        / f"{run_name}_house{house_id}_train.json"
    )

    evaluate = load_json(
        base
        / f"{run_name}_house{house_id}_evaluate.json"
    )

    return train, evaluate


rows = []


# ============================================================
# HYBRID RUNS
# ============================================================

for run_name in HYBRID_RUNS:

    for house_id in [1, 2]:

        train, evaluate = load_client(
            run_name,
            house_id,
        )

        perf = train["performance"]
        metrics = evaluate["metrics"]

        rows.append({
            "experiment_type":
                "Hybrid",

            "run":
                run_name,

            "house":
                house_id,

            "hardware":
                (
                    "Raspberry Pi 4"
                    if house_id == 1
                    else "WSL Laptop"
                ),

            "training_time_sec":
                perf["training_time_sec"],

            "training_time_min":
                perf["training_time_sec"] / 60,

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

            "eval_mae":
                metrics["mae"],

            "eval_rmse":
                metrics["rmse"],

            "eval_r2":
                metrics["r2"],

            "federated_round_sec":
                get_round_time(
                    run_name
                ),
        })


# ============================================================
# PC CONTROL
# ============================================================

for house_id in [1, 2]:

    train, evaluate = load_client(
        CONTROL_RUN,
        house_id,
    )

    perf = train["performance"]
    metrics = evaluate["metrics"]

    rows.append({
        "experiment_type":
            "PC Control",

        "run":
            CONTROL_RUN,

        "house":
            house_id,

        "hardware":
            "WSL Laptop",

        "training_time_sec":
            perf["training_time_sec"],

        "training_time_min":
            perf["training_time_sec"] / 60,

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

        "eval_mae":
            metrics["mae"],

        "eval_rmse":
            metrics["rmse"],

        "eval_r2":
            metrics["r2"],

        "federated_round_sec":
            get_round_time(
                CONTROL_RUN
            ),
    })


df = pd.DataFrame(rows)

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
print("HYBRID VS PC-ONLY CONTROL")
print("=" * 110)
print()

print(
    df.to_string(
        index=False
    )
)


# ============================================================
# HOUSE 1 HARDWARE COMPARISON
# ============================================================

pi = df[
    (df["experiment_type"] == "Hybrid")
    & (df["house"] == 1)
]

pc = df[
    (df["experiment_type"] == "PC Control")
    & (df["house"] == 1)
].iloc[0]


pi_time = pi[
    "training_time_sec"
].mean()

pc_time = pc[
    "training_time_sec"
]

slowdown = (
    pi_time / pc_time
)


print()
print("=" * 110)
print("HOUSE 1: SAME DATASET, DIFFERENT HARDWARE")
print("=" * 110)

print(
    f"Pi mean training time : "
    f"{pi_time:.2f} sec "
    f"({pi_time/60:.2f} min)"
)

print(
    f"PC training time      : "
    f"{pc_time:.2f} sec "
    f"({pc_time/60:.2f} min)"
)

print(
    f"Pi slowdown factor    : "
    f"{slowdown:.2f}x"
)

print()

print(
    f"Pi mean evaluation MAE: "
    f"{pi['eval_mae'].mean():.6f}"
)

print(
    f"PC evaluation MAE     : "
    f"{pc['eval_mae']:.6f}"
)

print()

print(
    f"Pi mean evaluation RMSE: "
    f"{pi['eval_rmse'].mean():.6f}"
)

print(
    f"PC evaluation RMSE     : "
    f"{pc['eval_rmse']:.6f}"
)

print()

print(
    f"Pi mean evaluation R2 : "
    f"{pi['eval_r2'].mean():.6f}"
)

print(
    f"PC evaluation R2      : "
    f"{pc['eval_r2']:.6f}"
)


hybrid_rounds = (
    df[
        df["experiment_type"]
        == "Hybrid"
    ][
        [
            "run",
            "federated_round_sec",
        ]
    ]
    .drop_duplicates()
)

control_round = (
    pc[
        "federated_round_sec"
    ]
)


print()
print("=" * 110)
print("FEDERATED ROUND TIME")
print("=" * 110)

print(
    f"Hybrid mean round time: "
    f"{hybrid_rounds['federated_round_sec'].mean():.2f} sec"
)

print(
    f"PC-only round time    : "
    f"{control_round:.2f} sec"
)

if control_round:
    print(
        f"Hybrid round slowdown : "
        f"{hybrid_rounds['federated_round_sec'].mean()/control_round:.2f}x"
    )


output = Path(
    "analysis/hardware_comparison.csv"
)

df.to_csv(
    output,
    index=False,
)

print()
print(
    "Saved:",
    output
)
