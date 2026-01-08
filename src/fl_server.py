import os, json
import flwr as fl

class LoggingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, out_dir: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        self.rounds = []
        os.makedirs(out_dir, exist_ok=True)

    def aggregate_evaluate(self, server_round, results, failures):
        out = super().aggregate_evaluate(server_round, results, failures)
        if results:
            total = sum(num for _, num, _ in results)
            avg_mae = sum(m["mae"] * num for _, num, m in results) / total
            self.rounds.append({"round": int(server_round), "val_mae": float(avg_mae)})
            with open(os.path.join(self.out_dir, "fl_round_metrics.json"), "w") as f:
                json.dump(self.rounds, f, indent=2)
        return out
