from pathlib import Path
from pprint import pprint

from flwr.app import (
    ArrayRecord,
    Context,
)

from flwr.serverapp import (
    Grid,
    ServerApp,
)

from flwr.serverapp.strategy import (
    FedAvg,
)

from .task import build_model


app = ServerApp()


@app.main()
def main(
    grid: Grid,
    context: Context,
):
    """Run federated averaging."""

    print()
    print("=" * 60)
    print(
        "FEDERATED HOUSEHOLD ENERGY "
        "EDGE EXPERIMENT"
    )
    print("=" * 60)

    model = build_model(
        learning_rate=float(
            context.run_config[
                "learning-rate"
            ]
        )
    )

    print(
        "Global model parameters:",
        model.count_params(),
    )

    initial_arrays = ArrayRecord(
        model.get_weights()
    )

    strategy = FedAvg(
        fraction_train=float(
            context.run_config[
                "fraction-train"
            ]
        ),

        fraction_evaluate=float(
            context.run_config[
                "fraction-evaluate"
            ]
        ),

        min_train_nodes=int(
            context.run_config[
                "min-train-nodes"
            ]
        ),

        min_evaluate_nodes=int(
            context.run_config[
                "min-evaluate-nodes"
            ]
        ),

        min_available_nodes=int(
            context.run_config[
                "min-available-nodes"
            ]
        ),
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=int(
            context.run_config[
                "num-server-rounds"
            ]
        ),
    )

    print()
    print("=" * 60)
    print(
        "FEDERATED TRAINING FINISHED"
    )
    print("=" * 60)

    print()
    print("Training metrics:")
    pprint(
        result.train_metrics_clientapp
    )

    print()
    print("Evaluation metrics:")
    pprint(
        result.evaluate_metrics_clientapp
    )

    final_weights = (
        result.arrays
        .to_numpy_ndarrays()
    )

    model.set_weights(
        final_weights
    )

    output_path = Path(
        "edge_federated_global.keras"
    )

    model.save(
        output_path
    )

    print()
    print(
        "Global model saved:",
        output_path,
    )
