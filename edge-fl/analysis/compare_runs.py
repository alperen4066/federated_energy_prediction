import json
from pathlib import Path

import pandas as pd


ROOT = Path("experiment_results")

RUNS = [
    "hybrid_run_02",
    "hybrid_run_03",
    "hybrid_run_04",
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


rows = []


for run_name in RUNS:

    result_dir = (
        ROOT
        / run_name
        / "client_results"
    )

    for house_id in [1, 2]:

        train_path = (
            result_dir
            / f"{run_name}_house{house_id}_train.json"
        )

        eval_path = (
            result_dir
            / f"{run_name}_house{house_id}_evaluate.json"
        )

        if not train_path.exists():
            print(
                "Missing:",
                train_path,
            )
            continue

        if not eval_path.exists():
            print(
                "Missing:",
                eval_path,
            )
            continue

        train = load_json(
            train_path
        )

        evaluate = load_json(
            eval_path
        )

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

        row = {
            "run":
                run_name,

            "house":
                house_id,

            "device":
                (
                    "Raspberry Pi 4"
                    if house_id == 1
                    else "WSL Laptop"
                ),

            "training_sequences":
                train.get(
                    "dataset",
                    {}
                ).get(
                    "training_sequences"
                ),

            "training_time_sec":
                perf.get(
                    "training_time_sec"
                ),

            "training_time_min":
                (
                    perf.get(
                        "training_time_sec",
                        0,
                    )
                    / 60
                ),

            "preprocessing_sec":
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
                    "peak_process_ram_mb",
                    perf.get(
                        "peak-ram-mb"
                    ),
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

            "training_loss":
                train_metrics.get(
                    "loss"
                ),

            "training_mae":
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
        }

        rows.append(
            row
        )


df = pd.DataFrame(
    rows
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
print("=" * 100)
print("RUN 2 VS RUN 3")
print("=" * 100)
print()

print(
    df.to_string(
        index=False
    )
)

output = Path(
    "analysis/hybrid_runs_comparison.csv"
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


# ----------------------------------------------------------
# Reproducibility summary
# ----------------------------------------------------------

numeric_columns = [
    "training_time_sec",
    "training_mae",
    "eval_mae",
    "eval_rmse",
    "eval_r2",
]


summary = (
    df
    .groupby(
        [
            "house",
            "device",
        ]
    )[numeric_columns]
    .agg(
        [
            "mean",
            "std",
        ]
    )
)

print()
print("=" * 100)
print("REPRODUCIBILITY SUMMARY")
print("=" * 100)
print()

print(summary)

summary.to_csv(
    "analysis/reproducibility_summary.csv"
)

print()
print(
    "Saved:",
    "analysis/reproducibility_summary.csv"
)
