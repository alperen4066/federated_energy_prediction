from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

ORIGINAL = pd.read_csv(
    ROOT
    / "outputs"
    / "experiments"
    / "experiment_results.csv"
)

EDGE_EXP = pd.read_csv(
    ROOT
    / "edge-fl"
    / "analysis"
    / "master_edge_experiments.csv"
)

EDGE_CLIENT = pd.read_csv(
    ROOT
    / "edge-fl"
    / "analysis"
    / "master_edge_client_results.csv"
)

OUT = (
    ROOT
    / "edge-fl"
    / "analysis"
    / "figures"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def save(name):
    path = OUT / name

    plt.tight_layout()
    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("Saved:", path)


# ============================================================
# 1. ORIGINAL: NUMBER OF CLIENTS VS R2
# ============================================================

df = (
    ORIGINAL[
        ORIGINAL["exp"] == "exp1_clients"
    ]
    .sort_values("num_clients")
)

plt.figure(figsize=(7, 4.5))

plt.plot(
    df["num_clients"],
    df["R2"],
    marker="o",
)

plt.xlabel("Number of Federated Clients")
plt.ylabel("R²")
plt.title(
    "Effect of Client Count on Federated Forecasting"
)
plt.grid(alpha=0.3)

save("01_original_clients_vs_r2.png")


# ============================================================
# 2. ORIGINAL: NUMBER OF ROUNDS VS R2
# ============================================================

df = (
    ORIGINAL[
        ORIGINAL["exp"] == "exp2_rounds"
    ]
    .sort_values("num_rounds")
)

plt.figure(figsize=(7, 4.5))

plt.plot(
    df["num_rounds"],
    df["R2"],
    marker="o",
)

plt.xlabel("Federated Rounds")
plt.ylabel("R²")
plt.title(
    "Effect of Federated Training Rounds"
)
plt.grid(alpha=0.3)

save("02_original_rounds_vs_r2.png")


# ============================================================
# 3. IID VS NON-IID
# ============================================================

df = ORIGINAL[
    ORIGINAL["exp"].isin(
        [
            "exp3_iid",
            "exp3_non_iid",
        ]
    )
].copy()

df["Distribution"] = df["iid"].map({
    True: "IID",
    False: "Non-IID",
})

plt.figure(figsize=(6, 4.5))

plt.bar(
    df["Distribution"],
    df["R2"],
)

plt.ylabel("R²")
plt.title(
    "IID vs Non-IID Federated Performance"
)

save("03_original_iid_vs_non_iid_r2.png")


# ============================================================
# 4. HOUSE 1: PI VS PC LOCAL TRAINING TIME
# ============================================================

pi = EDGE_CLIENT[
    (
        EDGE_CLIENT["hardware"]
        == "Raspberry Pi 4"
    )
    &
    (
        EDGE_CLIENT["experiment"].isin(
            [
                "hybrid_run_02",
                "hybrid_run_03",
                "hybrid_run_04",
            ]
        )
    )
]

pc = EDGE_CLIENT[
    (
        EDGE_CLIENT["experiment"]
        == "pc_control_run_01"
    )
    &
    (
        EDGE_CLIENT["house"]
        == 1
    )
].iloc[0]

pi_mean = pi[
    "training_time_min"
].mean()

pc_time = pc[
    "training_time_min"
]

plt.figure(figsize=(6, 4.5))

plt.bar(
    [
        "Raspberry Pi 4",
        "WSL Laptop",
    ],
    [
        pi_mean,
        pc_time,
    ],
)

plt.ylabel("Local Training Time (minutes)")
plt.title(
    "Same House 1 Model: Raspberry Pi vs Laptop"
)

plt.text(
    0,
    pi_mean + 0.3,
    f"{pi_mean:.2f} min",
    ha="center",
)

plt.text(
    1,
    pc_time + 0.3,
    f"{pc_time:.2f} min",
    ha="center",
)

save("04_pi_vs_pc_training_time.png")


# ============================================================
# 5. FEDERATED ROUND: HYBRID VS PC CONTROL
# ============================================================

hybrid = EDGE_EXP[
    EDGE_EXP["experiment_type"]
    == "2-client hybrid"
]

hybrid_mean = hybrid[
    "round_time_min"
].mean()

pc_control = EDGE_EXP[
    EDGE_EXP["experiment_type"]
    == "2-client PC control"
].iloc[0]

pc_round = pc_control[
    "round_time_min"
]

plt.figure(figsize=(6, 4.5))

plt.bar(
    [
        "Pi + Laptop",
        "Laptop + Laptop",
    ],
    [
        hybrid_mean,
        pc_round,
    ],
)

plt.ylabel("Federated Round Time (minutes)")
plt.title(
    "Hardware Effect on Synchronous FedAvg Round Time"
)

plt.text(
    0,
    hybrid_mean + 0.3,
    f"{hybrid_mean:.2f}",
    ha="center",
)

plt.text(
    1,
    pc_round + 0.3,
    f"{pc_round:.2f}",
    ha="center",
)

save("05_hybrid_vs_pc_round_time.png")


# ============================================================
# 6. PI REPRODUCIBILITY
# ============================================================

plt.figure(figsize=(7, 4.5))

plt.bar(
    pi["experiment"],
    pi["training_time_min"],
)

plt.ylabel("Pi Local Training Time (minutes)")
plt.title(
    "Raspberry Pi Training-Time Reproducibility"
)

plt.xticks(rotation=15)

save("06_pi_reproducibility.png")


# ============================================================
# 7. FIVE CLIENT PER-HOUSE R2
# ============================================================

five = EDGE_CLIENT[
    EDGE_CLIENT["experiment"]
    == "hybrid_5client_run_01"
].sort_values("house")

labels = []

for _, row in five.iterrows():

    if row["house"] == 1:
        labels.append(
            "House 1\nPi"
        )
    else:
        labels.append(
            f"House {int(row['house'])}\nWSL"
        )

plt.figure(figsize=(8, 4.5))

plt.bar(
    labels,
    five["eval_r2"],
)

plt.ylabel("Validation R²")
plt.title(
    "Five-Client Hardware-in-the-Loop Performance"
)

save("07_five_client_per_house_r2.png")


# ============================================================
# 8. AVAILABILITY: ROUND TIME
# ============================================================

five_exp = EDGE_EXP[
    EDGE_EXP["experiment"]
    == "hybrid_5client_run_01"
].iloc[0]

availability = EDGE_EXP[
    EDGE_EXP["experiment"]
    == "availability_4of5_run_01"
].iloc[0]

plt.figure(figsize=(6, 4.5))

plt.bar(
    [
        "5 clients\nPi available",
        "4 clients\nPi unavailable",
    ],
    [
        five_exp["round_time_min"],
        availability["round_time_min"],
    ],
)

plt.ylabel("Round Time (minutes)")
plt.title(
    "Client Availability Experiment"
)

save("08_availability_round_time.png")


# ============================================================
# 9. AVAILABILITY: FEDERATED R2
# ============================================================

plt.figure(figsize=(6, 4.5))

plt.bar(
    [
        "5 clients\nPi available",
        "4 clients\nPi unavailable",
    ],
    [
        five_exp["server_eval_r2"],
        availability["server_eval_r2"],
    ],
)

plt.ylabel("Federated R²")
plt.title(
    "Federated Performance Under Client Unavailability"
)

save("09_availability_r2.png")


# ============================================================
# 10. PI HARDWARE SUMMARY
# ============================================================

telemetry = pi[
    pi["peak_ram_mb"].notna()
]

summary = pd.DataFrame({
    "Metric": [
        "Peak RAM (GB)",
        "Average CPU (%)",
        "Maximum Temperature (°C)",
    ],

    "Value": [
        telemetry[
            "peak_ram_mb"
        ].mean() / 1024,

        telemetry[
            "avg_cpu_percent"
        ].mean(),

        telemetry[
            "max_temperature_c"
        ].max(),
    ],
})

plt.figure(figsize=(7, 4.5))

plt.bar(
    summary["Metric"],
    summary["Value"],
)

plt.title(
    "Raspberry Pi Resource Utilisation"
)

plt.xticks(rotation=15)

save("10_pi_resource_summary.png")


print()
print("=" * 80)
print("ALL FINAL FIGURES CREATED")
print("=" * 80)

print()
print("Output folder:")
print(OUT)
