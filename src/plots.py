import os, json
import matplotlib.pyplot as plt

def plot_fl_curve(out_dir: str):
    fp = os.path.join(out_dir, "fl_round_metrics.json")
    if not os.path.exists(fp):
        return
    rounds = json.load(open(fp))
    xs = [r["round"] for r in rounds]
    ys = [r["val_mae"] for r in rounds]

    plt.figure(figsize=(7,4))
    plt.plot(xs, ys, marker="o")
    plt.title("Federated validation MAE over rounds")
    plt.xlabel("Round")
    plt.ylabel("Val MAE")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fl_val_mae.png"), dpi=200)
    plt.close()

def plot_centralized_history(out_dir: str):
    fp = os.path.join(out_dir, "centralized_history.json")
    if not os.path.exists(fp):
        return
    h = json.load(open(fp))
    plt.figure(figsize=(7,4))
    plt.plot(h["loss"], label="train loss")
    plt.plot(h["val_loss"], label="val loss")
    plt.title("Centralized training")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "centralized_loss.png"), dpi=200)
    plt.close()

def plot_final_comparison(out_dir: str):
    c_path = os.path.join(out_dir, "centralized_metrics.json")
    f_path = os.path.join(out_dir, "federated_metrics.json")
    if not (os.path.exists(c_path) and os.path.exists(f_path)):
        return

    c = json.load(open(c_path))
    f = json.load(open(f_path))

    labels = ["MAE", "RMSE", "R2"]
    c_vals = [c["MAE"], c["RMSE"], c["R2"]]
    f_vals = [f["MAE"], f["RMSE"], f["R2"]]

    x = range(len(labels))
    plt.figure(figsize=(7,4))
    plt.bar([i-0.2 for i in x], c_vals, width=0.4, label="Centralized")
    plt.bar([i+0.2 for i in x], f_vals, width=0.4, label="Federated")
    plt.xticks(list(x), labels)
    plt.title("Final metrics (pooled test)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "final_comparison.png"), dpi=200)
    plt.close()
