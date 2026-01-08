from dataclasses import dataclass

@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "outputs"

    # Data
    house_ids: tuple = (1, 2, 3, 4, 5)     # pick 3–10 houses as required [file:1]
    target_col: str = "Aggregate"
    time_col: str = "Time"

    # Resampling to make the problem lighter than 8-second raw (good for laptop)
    resample_rule: str = "15min"  # "1min" or "15min"
    sequence_len: int = 96       # 60 minutes history -> predict next step
    horizon: int = 1             # predict next step

    # Splits
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15

    # Centralized training
    epochs: int = 20
    batch_size: int = 64

    # Federated
    num_rounds: int = 20
    local_epochs: int = 1
