import os, json
import numpy as np
import flwr as fl

from src.fl_client import EnergyClient
from src.fl_server import LoggingFedAvg

def run_federated(federated: dict, out_dir: str, num_rounds: int, local_epochs: int, seq_len: int, n_features: int, out_steps: int, client_num_cpus: int = 4):
    os.makedirs(out_dir, exist_ok=True)

    house_ids = list(federated.keys())
    num_clients = len(house_ids)

    def client_fn(cid: str):
        idx = int(cid)
        hid = house_ids[idx]
        return EnergyClient(
            cid=hid,
            data=federated[hid],
            local_epochs=local_epochs,
            seq_len=seq_len,
            n_features=n_features,
            out_steps=out_steps,
        ).to_client()

    strategy = LoggingFedAvg(
        out_dir=out_dir,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
    )

    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": float(client_num_cpus), "num_gpus": 0.0},
    )

    with open(os.path.join(out_dir, "fl_history.json"), "w") as f:
        json.dump(hist.metrics_distributed, f, indent=2, default=str)

    if strategy.last_parameters is not None:
        nds = fl.common.parameters_to_ndarrays(strategy.last_parameters)
        np.savez(os.path.join(out_dir, "fl_final_weights.npz"), *nds)

    return strategy
