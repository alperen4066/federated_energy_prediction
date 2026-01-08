import os
import json
import flwr as fl

class LoggingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg + round logging. Compatible with current Flower result types. [web:95][web:97]"""

    def __init__(self, out_dir: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        self.rounds = []
        os.makedirs(out_dir, exist_ok=True)

    def aggregate_evaluate(self, server_round, results, failures):
        # Let Flower compute aggregation correctly [web:97]
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )

        # In current Flower, results are pairs: (client_proxy, EvaluateRes) [web:95][web:97]
        if results:
            total = sum(evaluate_res.num_examples for _, evaluate_res in results)
            avg_mae = (
                sum(
                    evaluate_res.metrics.get("mae", 0.0) * evaluate_res.num_examples
                    for _, evaluate_res in results
                )
                / max(total, 1)
            )

            self.rounds.append(
                {
                    "round": int(server_round),
                    "val_loss": float(aggregated_loss or 0.0),
                    "val_mae": float(avg_mae),
                }
            )
            with open(os.path.join(self.out_dir, "fl_round_metrics.json"), "w") as f:
                json.dump(self.rounds, f, indent=2)

        return aggregated_loss, aggregated_metrics
