import os, time, json , subprocess
import pandas as pd

def read_json(p):
    with open(p, "r") as f:
        return json.load(f)

def train_federated(num_clients, num_rounds, iid, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        "python3", "src_new/train_federated.py",
        "--num_clients", str(num_clients),
        "--num_rounds", str(num_rounds),
        "--iid", "1" if iid else "0",
        "--out_dir", out_dir,
    ]

    t0 = time.time()
    subprocess.run(cmd, check=True)
    t1 = time.time()

    metrics = read_json(os.path.join(out_dir, "federated_metrics.json"))
    metrics["train_time_sec"] = t1 - t0
    return metrics

def run():
    out_root = os.environ.get("OUT_ROOT", "outputs/experiments")
    os.makedirs(out_root, exist_ok=True)

    # Contract-required experiment grid [file:327]
    configs = [
        # Experiment 1: vary clients [file:327]
        {"exp": "exp1_clients", "num_clients": 3,  "num_rounds": 20, "iid": False},
        {"exp": "exp1_clients", "num_clients": 5,  "num_rounds": 20, "iid": False},
        {"exp": "exp1_clients", "num_clients": 10, "num_rounds": 20, "iid": False},

        # Experiment 2: vary rounds [file:327]
        {"exp": "exp2_rounds", "num_clients": 5, "num_rounds": 10, "iid": False},
        {"exp": "exp2_rounds", "num_clients": 5, "num_rounds": 20, "iid": False},
        {"exp": "exp2_rounds", "num_clients": 5, "num_rounds": 50, "iid": False},

        # Experiment 3: IID vs non-IID [file:327]
        {"exp": "exp3_iid", "num_clients": 5, "num_rounds": 20, "iid": True},
        {"exp": "exp3_non_iid", "num_clients": 5, "num_rounds": 20, "iid": False},
    ]

    rows = []
    for cfg in configs:
        tag = f"{cfg['exp']}_C{cfg['num_clients']}_R{cfg['num_rounds']}_{'iid' if cfg['iid'] else 'non_iid'}"
        out_dir = os.path.join(out_root, tag)
        os.makedirs(out_dir, exist_ok=True)

        t0 = time.time()
        metrics = train_federated(
            num_clients=cfg["num_clients"],
            num_rounds=cfg["num_rounds"],
            iid=cfg["iid"],
            out_dir=out_dir,
        )
        t1 = time.time()

        record = {**cfg, **metrics}
        record["run_tag"] = tag
        record["wall_time_sec"] = t1 - t0

        with open(os.path.join(out_dir, "run_summary.json"), "w") as f:
            json.dump(record, f, indent=2)

        rows.append(record)
        print("Finished:", tag, "->", {k: record[k] for k in ["MAE","RMSE","R2"] if k in record})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, "experiment_results.csv"), index=False)
    print("\nSaved:", os.path.join(out_root, "experiment_results.csv"))

if __name__ == "__main__":
    run()
