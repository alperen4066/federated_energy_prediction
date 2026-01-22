import flwr as fl
from src.model import build_model

class EnergyClient(fl.client.NumPyClient):
    def __init__(self, cid: int, data: dict, local_epochs: int, seq_len: int, n_features: int, out_steps: int):
        self.cid = cid
        self.data = data
        self.local_epochs = local_epochs
        self.model = build_model(seq_len=seq_len, n_features=n_features, out_steps=out_steps)

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(
            self.data["X_train"], self.data["y_train"],
            epochs=self.local_epochs,
            batch_size=128,
            verbose=0,
        )
        return self.model.get_weights(), len(self.data["X_train"]), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, mae = self.model.evaluate(self.data["X_val"], self.data["y_val"], verbose=0)
        return float(loss), len(self.data["X_val"]), {"mae": float(mae)}
