import os
import json
import flwr as fl

from src.fl_client import EnergyClient
from src.fl_server import LoggingFedAvg

def run_federated(federated: dict, out_dir: str, num_rounds: int, local_epochs: int):
    os.makedirs(out_dir, exist_ok=True)

    house_ids = list(federated.keys())
    num_clients = len(house_ids)

    def client_fn(cid: str):
        # Flower expects a Client; convert from NumPyClient to Client [web:95]
        idx = int(cid)
        hid = house_ids[idx]
        return EnergyClient(cid=hid, data=federated[hid], local_epochs=local_epochs).to_client()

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
    )

    with open(os.path.join(out_dir, "fl_history.json"), "w") as f:
        json.dump(hist.metrics_distributed, f, indent=2, default=str)

    return strategy
