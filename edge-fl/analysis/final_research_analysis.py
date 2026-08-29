import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_PATH = (
    ROOT
    / "outputs"
    / "experiments"
    / "experiment_results.csv"
)

EDGE_EXP_PATH = (
    ROOT
    / "edge-fl"
    / "analysis"
    / "master_edge_experiments.csv"
)

EDGE_CLIENT_PATH = (
    ROOT
    / "edge-fl"
    / "analysis"
    / "master_edge_client_results.csv"
)

OUT = (
    ROOT
    / "edge-fl"
    / "analysis"
)

original = pd.read_csv(ORIGINAL_PATH)
edge_exp = pd.read_csv(EDGE_EXP_PATH)
edge_client = pd.read_csv(EDGE_CLIENT_PATH)


print()
print("=" * 110)
print("FINAL RESEARCH ANALYSIS")
print("=" * 110)


# ============================================================
# ORIGINAL RESEARCH
# ============================================================

print()
print("=" * 110)
print("1. ORIGINAL FEDERATED LEARNING EXPERIMENTS")
print("=" * 110)


clients = (
    original[
        original["exp"] == "exp1_clients"
    ]
    .sort_values("num_clients")
)

rounds = (
    original[
        original["exp"] == "exp2_rounds"
    ]
    .sort_values("num_rounds")
)

distribution = original[
    original["exp"].isin(
        ["exp3_iid", "exp3_non_iid"]
    )
]


print()
print("CLIENT COUNT EXPERIMENT")
print(
    clients[
        [
            "num_clients",
            "num_rounds",
            "MAE",
            "RMSE",
            "R2",
            "wall_time_sec",
        ]
    ].to_string(index=False)
)


print()
print("ROUND COUNT EXPERIMENT")
print(
    rounds[
        [
            "num_clients",
            "num_rounds",
            "MAE",
            "RMSE",
            "R2",
            "wall_time_sec",
        ]
    ].to_string(index=False)
)


print()
print("IID VS NON-IID")
print(
    distribution[
        [
            "run_tag",
            "iid",
            "MAE",
            "RMSE",
            "R2",
            "wall_time_sec",
        ]
    ].to_string(index=False)
)


best_r2 = original.loc[
    original["R2"].idxmax()
]

best_mae = original.loc[
    original["MAE"].idxmin()
]

best_rmse = original.loc[
    original["RMSE"].idxmin()
]


print()
print("BEST ORIGINAL RESULTS")
print(
    f"Highest R2 : {best_r2['R2']:.6f} "
    f"({best_r2['run_tag']})"
)

print(
    f"Lowest MAE : {best_mae['MAE']:.6f} "
    f"({best_mae['run_tag']})"
)

print(
    f"Lowest RMSE: {best_rmse['RMSE']:.6f} "
    f"({best_rmse['run_tag']})"
)


# ============================================================
# EDGE EXTENSION
# ============================================================

print()
print("=" * 110)
print("2. RASPBERRY PI EDGE EXTENSION")
print("=" * 110)


hybrid = edge_exp[
    edge_exp["experiment_type"]
    == "2-client hybrid"
]

pc_control = edge_exp[
    edge_exp["experiment_type"]
    == "2-client PC control"
].iloc[0]

five_client = edge_exp[
    edge_exp["experiment_type"]
    == "5-client hybrid"
].iloc[0]

availability = edge_exp[
    edge_exp["experiment_type"]
    == "4-of-5 availability"
].iloc[0]


print()
print("2-CLIENT HYBRID REPEATED RUNS")

print(
    hybrid[
        [
            "experiment",
            "round_time_min",
            "server_eval_mae",
            "server_eval_rmse",
            "server_eval_r2",
        ]
    ].to_string(index=False)
)


print()
print("2-CLIENT HYBRID MEAN")

print(
    f"Round time : "
    f"{hybrid['round_time_min'].mean():.2f} min"
)

print(
    f"MAE        : "
    f"{hybrid['server_eval_mae'].mean():.6f}"
)

print(
    f"RMSE       : "
    f"{hybrid['server_eval_rmse'].mean():.6f}"
)

print(
    f"R2         : "
    f"{hybrid['server_eval_r2'].mean():.6f}"
)


# ============================================================
# RASPBERRY PI HARDWARE
# ============================================================

pi = edge_client[
    edge_client["hardware"]
    == "Raspberry Pi 4"
]

pi_repeated = pi[
    pi["experiment"].isin(
        [
            "hybrid_run_02",
            "hybrid_run_03",
            "hybrid_run_04",
        ]
    )
]


print()
print("=" * 110)
print("3. RASPBERRY PI HARDWARE RESULTS")
print("=" * 110)


print(
    f"Mean local training time : "
    f"{pi_repeated['training_time_min'].mean():.2f} min"
)

print(
    f"Training-time std        : "
    f"{pi_repeated['training_time_sec'].std():.2f} sec"
)

print(
    f"Mean Pi evaluation MAE   : "
    f"{pi_repeated['eval_mae'].mean():.6f}"
)

print(
    f"Mean Pi evaluation RMSE  : "
    f"{pi_repeated['eval_rmse'].mean():.6f}"
)

print(
    f"Mean Pi evaluation R2    : "
    f"{pi_repeated['eval_r2'].mean():.6f}"
)


telemetry_pi = pi[
    pi["peak_ram_mb"].notna()
]


print(
    f"Mean peak RAM            : "
    f"{telemetry_pi['peak_ram_mb'].mean():.2f} MB"
)

print(
    f"Mean CPU utilisation     : "
    f"{telemetry_pi['avg_cpu_percent'].mean():.2f}%"
)

print(
    f"Maximum observed temp    : "
    f"{telemetry_pi['max_temperature_c'].max():.2f} C"
)


# ============================================================
# MATCHED HARDWARE CONTROL
# ============================================================

pc_house1 = edge_client[
    (
        edge_client["experiment"]
        == "pc_control_run_01"
    )
    &
    (
        edge_client["house"]
        == 1
    )
].iloc[0]


pi_time = (
    pi_repeated[
        "training_time_sec"
    ].mean()
)

pc_time = (
    pc_house1[
        "training_time_sec"
    ]
)

local_slowdown = (
    pi_time / pc_time
)

hybrid_round_time = (
    hybrid[
        "round_time_sec"
    ].mean()
)

pc_round_time = (
    pc_control[
        "round_time_sec"
    ]
)

round_slowdown = (
    hybrid_round_time
    / pc_round_time
)


print()
print("=" * 110)
print("4. MATCHED HARDWARE COMPARISON")
print("=" * 110)

print(
    f"House 1 Pi training       : "
    f"{pi_time/60:.2f} min"
)

print(
    f"House 1 PC training       : "
    f"{pc_time/60:.2f} min"
)

print(
    f"Pi local slowdown         : "
    f"{local_slowdown:.2f}x"
)

print(
    f"Hybrid federated round    : "
    f"{hybrid_round_time/60:.2f} min"
)

print(
    f"PC-only federated round   : "
    f"{pc_round_time/60:.2f} min"
)

print(
    f"Federated-round slowdown  : "
    f"{round_slowdown:.2f}x"
)

print()
print("HOUSE 1 PREDICTION PERFORMANCE")

print(
    f"Pi mean MAE : "
    f"{pi_repeated['eval_mae'].mean():.6f}"
)

print(
    f"PC MAE      : "
    f"{pc_house1['eval_mae']:.6f}"
)

print(
    f"Pi mean RMSE: "
    f"{pi_repeated['eval_rmse'].mean():.6f}"
)

print(
    f"PC RMSE     : "
    f"{pc_house1['eval_rmse']:.6f}"
)

print(
    f"Pi mean R2  : "
    f"{pi_repeated['eval_r2'].mean():.6f}"
)

print(
    f"PC R2       : "
    f"{pc_house1['eval_r2']:.6f}"
)


# ============================================================
# FIVE CLIENT DEPLOYMENT
# ============================================================

print()
print("=" * 110)
print("5. FIVE-CLIENT HARDWARE-IN-THE-LOOP DEPLOYMENT")
print("=" * 110)

print("Clients                 : 5")
print("Physical Pi client      : House 1")
print(
    f"Round time              : "
    f"{five_client['round_time_min']:.2f} min"
)

print(
    f"Federated MAE           : "
    f"{five_client['server_eval_mae']:.6f}"
)

print(
    f"Federated RMSE          : "
    f"{five_client['server_eval_rmse']:.6f}"
)

print(
    f"Federated R2            : "
    f"{five_client['server_eval_r2']:.6f}"
)


# ============================================================
# AVAILABILITY
# ============================================================

print()
print("=" * 110)
print("6. CLIENT AVAILABILITY")
print("=" * 110)

print(
    f"5-client round time     : "
    f"{five_client['round_time_min']:.2f} min"
)

print(
    f"4-client round time     : "
    f"{availability['round_time_min']:.2f} min"
)

print(
    f"Round-time ratio        : "
    f"{five_client['round_time_sec'] / availability['round_time_sec']:.2f}x"
)

print(
    f"5-client R2             : "
    f"{five_client['server_eval_r2']:.6f}"
)

print(
    f"4-client R2             : "
    f"{availability['server_eval_r2']:.6f}"
)

print(
    "Availability result     : "
    "Federation completed with the remaining "
    "four clients while the Pi client was unavailable."
)


# ============================================================
# SAVE PRESENTATION-READY KEY RESULTS
# ============================================================

key_results = pd.DataFrame([
    {
        "result":
            "Original highest R2",
        "value":
            best_r2["R2"],
        "unit":
            "R2",
        "source":
            best_r2["run_tag"],
    },
    {
        "result":
            "Pi mean local training time",
        "value":
            pi_repeated["training_time_min"].mean(),
        "unit":
            "minutes",
        "source":
            "hybrid_run_02-04",
    },
    {
        "result":
            "Pi local slowdown vs PC",
        "value":
            local_slowdown,
        "unit":
            "x",
        "source":
            "matched House 1 control",
    },
    {
        "result":
            "Hybrid round slowdown vs PC",
        "value":
            round_slowdown,
        "unit":
            "x",
        "source":
            "2-client matched control",
    },
    {
        "result":
            "Pi maximum temperature",
        "value":
            telemetry_pi[
                "max_temperature_c"
            ].max(),
        "unit":
            "C",
        "source":
            "edge telemetry",
    },
    {
        "result":
            "5-client hybrid R2",
        "value":
            five_client[
                "server_eval_r2"
            ],
        "unit":
            "R2",
        "source":
            "hybrid_5client_run_01",
    },
    {
        "result":
            "4-of-5 availability R2",
        "value":
            availability[
                "server_eval_r2"
            ],
        "unit":
            "R2",
        "source":
            "availability_4of5_run_01",
    },
])


output = (
    OUT
    / "final_key_results.csv"
)

key_results.to_csv(
    output,
    index=False,
)


print()
print("=" * 110)
print("FINAL STATUS")
print("=" * 110)

print(
    "Original simulation experiments : COMPLETE"
)

print(
    "Physical edge validation        : COMPLETE"
)

print(
    "Matched hardware control        : COMPLETE"
)

print(
    "Five-client deployment          : COMPLETE"
)

print(
    "Client availability test        : COMPLETE"
)

print()
print("Saved:", output)
