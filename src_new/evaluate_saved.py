import os, json
import numpy as np

def load_metrics(metrics_path):
    with open(metrics_path, "r") as f:
        return json.load(f)

def main():
    # Use your paths directly (works everywhere)
    central_dir = "../federated_energy_prediction/central_outputs"
    fed_dir     = "../federated_energy_prediction/fed_outputs"

    central_metrics_path = os.path.join(central_dir, "central_metrics.json")
    fed_metrics_path     = os.path.join(fed_dir, "federated_metrics.json")

    central_metrics = load_metrics(central_metrics_path)
    fed_metrics     = load_metrics(fed_metrics_path)

    print("\nCentral metrics:", central_metrics)
    print("Fed metrics:", fed_metrics)

    yc = np.load(os.path.join(central_dir, "y_test.npy")).reshape(-1)
    yf = np.load(os.path.join(fed_dir, "y_test.npy")).reshape(-1)
    print("Same pooled test set y_true?", np.allclose(yc, yf))

if __name__ == "__main__":
    main()
