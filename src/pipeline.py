import os, json

from src.config import Config
from src.data_refit import prepare_federated_refit, stack_centralized
from src.centralized_train import train_centralized
from src.fl_run import run_federated
from src.fl_evaluate import evaluate_federated_global
from src.plots import plot_centralized_history, plot_fl_curve, plot_final_comparison

def run_all():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    federated, _ = prepare_federated_refit(
        data_dir=cfg.data_dir,
        house_ids=cfg.house_ids,
        target_col=cfg.target_col,
        resample_rule=cfg.resample_rule,
        seq_len=cfg.sequence_len,
        horizon=cfg.horizon,
        train_frac=cfg.train_frac,
        val_frac=cfg.val_frac,
        add_time_feats=True,
    )

    shapes = {str(hid): {k: list(v.shape) for k, v in d.items()} for hid, d in federated.items()}
    with open(os.path.join(cfg.out_dir, "data_shapes.json"), "w") as f:
        json.dump(shapes, f, indent=2)

    # Centralized baseline
    centralized = stack_centralized(federated)
    train_centralized(
        centralized,
        out_dir=cfg.out_dir,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
    )

    # Federated training
    run_federated(
        federated,
        out_dir=cfg.out_dir,
        num_rounds=cfg.num_rounds,
        local_epochs=cfg.local_epochs,
    )

    # Federated evaluation on pooled test (fair comparison) [file:1]
    evaluate_federated_global(federated, cfg.out_dir)

    # Plots
    plot_centralized_history(cfg.out_dir)
    plot_fl_curve(cfg.out_dir)
    plot_final_comparison(cfg.out_dir)

    print("Done. Improved pipeline outputs saved to:", cfg.out_dir)
