import re
from pathlib import Path

ROOT = Path("experiment_results")


def extract(run):
    path = ROOT / run / "server_console.txt"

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

    result = {
        "time": (
            float(time_match.group(1))
            if time_match
            else None
        )
    }

    if eval_matches:
        loss, mae, rmse, r2 = (
            eval_matches[-1]
        )

        result.update({
            "loss": float(loss),
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        })

    return result


full = extract(
    "hybrid_5client_run_01"
)

available = extract(
    "availability_4of5_run_01"
)


print()
print("=" * 80)
print("AVAILABILITY COMPARISON")
print("=" * 80)

print()
print("5-CLIENT HYBRID")
print("Clients available : 5")
print("Raspberry Pi      : YES")
print(
    f"Round time        : "
    f"{full['time']:.2f} sec "
    f"({full['time']/60:.2f} min)"
)
print(f"MAE               : {full['mae']:.6f}")
print(f"RMSE              : {full['rmse']:.6f}")
print(f"R2                : {full['r2']:.6f}")

print()
print("4-OF-5 AVAILABILITY")
print("Clients available : 4")
print("Raspberry Pi      : NO")
print(
    f"Round time        : "
    f"{available['time']:.2f} sec "
    f"({available['time']/60:.2f} min)"
)
print(f"MAE               : {available['mae']:.6f}")
print(f"RMSE              : {available['rmse']:.6f}")
print(f"R2                : {available['r2']:.6f}")

print()
print("=" * 80)
print("DIFFERENCE")
print("=" * 80)

ratio = (
    full["time"]
    / available["time"]
)

print(
    f"Round-time ratio  : "
    f"{ratio:.2f}x"
)

print(
    f"R2 difference     : "
    f"{available['r2'] - full['r2']:+.6f}"
)

print(
    f"MAE difference    : "
    f"{available['mae'] - full['mae']:+.6f}"
)

print()
print(
    "RESULT: Federation completed successfully "
    "with four available clients while "
    "the Raspberry Pi client was unavailable."
)
