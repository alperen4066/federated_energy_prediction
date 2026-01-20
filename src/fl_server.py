import os, json
import flwr as fl

class LoggingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, out_dir: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        self.rounds = []
        self.last_parameters = None
        os.makedirs(out_dir, exist_ok=True)

    def aggregate_fit(self, server_round, results, failures):
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return None
        params, metrics = aggregated
        self.last_parameters = params
        # Save latest params each round (so you can evaluate any round)
        fl.common.parameters_to_ndarrays(params)  # ensures params is valid
        with open(os.path.join(self.out_dir, "fl_last_round.txt"), "w") as f:
            f.write(str(server_round))
        return params, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)

        if results:
            total = sum(evaluate_res.num_examples for _, evaluate_res in results)
            avg_mae = (
                sum(evaluate_res.metrics.get("mae", 0.0) * evaluate_res.num_examples for _, evaluate_res in results)
                / max(total, 1)
            )
            self.rounds.append({"round": int(server_round), "val_loss": float(aggregated_loss or 0.0), "val_mae": float(avg_mae)})
            with open(os.path.join(self.out_dir, "fl_round_metrics.json"), "w") as f:
                json.dump(self.rounds, f, indent=2)

        return aggregated_loss, aggregated_metrics
