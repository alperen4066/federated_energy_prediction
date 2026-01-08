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

def write_comparison(out_dir: str):
    c = json.load(open(os.path.join(out_dir, "centralized_metrics.json")))
    # FL test evaluation is optional; many students compare centralized test vs FL validation/heldout
    # For a clean comparison, extend later to evaluate final global model on a pooled test set.
    with open(os.path.join(out_dir, "comparison_note.txt"), "w") as f:
        f.write(f"Centralized test metrics: {c}\n")
