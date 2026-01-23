# src_new/collect_results.py
import os, json
import pandas as pd

OUT_ROOT = os.environ.get("OUT_ROOT", "outputs/experiments")

def read_json(p):
    with open(p, "r") as f:
        return json.load(f)

rows = []
for name in sorted(os.listdir(OUT_ROOT)):
    exp_dir = os.path.join(OUT_ROOT, name)
    if not os.path.isdir(exp_dir):
        continue

    # Prefer run_summary.json (it already merges cfg + metrics)
    summary_path = os.path.join(exp_dir, "run_summary.json")
    if os.path.exists(summary_path):
        rows.append(read_json(summary_path))
        continue

    # Fallback: reconstruct from run_config + federated_metrics
    cfg_path = os.path.join(exp_dir, "run_config.json")
    met_path = os.path.join(exp_dir, "federated_metrics.json")
    if os.path.exists(cfg_path) and os.path.exists(met_path):
        cfg = read_json(cfg_path)
        met = read_json(met_path)
        rows.append({**cfg, **met, "run_tag": name})

df = pd.DataFrame(rows)

# Optional: keep stable column order if present
preferred = ["exp","num_clients","num_rounds","iid","MAE","RMSE","R2","train_time_sec","wall_time_sec","run_tag"]
cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
df = df[cols].sort_values(["exp","num_clients","num_rounds","iid"], na_position="last")

out_csv = os.path.join(OUT_ROOT, "experiment_results.csv")
df.to_csv(out_csv, index=False)
print("Wrote:", out_csv, "rows:", len(df))
