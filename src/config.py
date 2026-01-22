from dataclasses import dataclass

@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "outputs"

    # Start with (1,2,3,4,5). Add 11 after it's stable.
    house_ids: tuple = (1, 2, 3, 4, 5)

    target_col: str = "Aggregate"
    resample_rule: str = "15min"

    # Seq2Seq forecasting
    sequence_len: int = 96   # 24h history (96 * 15min)
    out_steps: int = 4       # predict next 1 hour (4 * 15min)

    train_frac: float = 0.70
    val_frac: float = 0.15

    # Training
    epochs: int = 60
    batch_size: int = 256

    # Federated
    num_rounds: int = 10
    local_epochs: int = 1

    # Features
    use_appliance_features: bool = True

    # Ray/Flower simulation stability (increase if OOM)
    client_num_cpus: int = 6
