from dataclasses import dataclass

@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "outputs"

    # clients
    house_ids: tuple = (1, 2, 3, 4, 5)  # later test (1,2,3) and (1..10) [file:1]
    target_col: str = "Aggregate"
    time_col: str = "Time"

    # better speed + stable learning
    resample_rule: str = "15min"
    sequence_len: int = 96       # 24 hours history at 15-min resolution
    horizon: int = 1

    train_frac: float = 0.70
    val_frac: float = 0.15

    # training
    epochs: int = 50
    batch_size: int = 128

    # federated
    num_rounds: int = 30
    local_epochs: int = 1
