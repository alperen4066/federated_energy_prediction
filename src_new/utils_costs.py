def estimate_model_bytes(model_params: int, dtype_bytes: int = 4) -> int:
    # float32 = 4 bytes [file:327]
    return model_params * dtype_bytes

def estimate_fl_communication_bytes(model_bytes: int, num_clients: int, num_rounds: int) -> int:
    """
    Simplified: each round, each client uploads model update (~model_bytes),
    and server sends global model back (~model_bytes). [file:327]
    Total ~ 2 * num_clients * num_rounds * model_bytes
    """
    return 2 * num_clients * num_rounds * model_bytes

def bytes_to_mb(b: int) -> float:
    return b / (1024**2)
