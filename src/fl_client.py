import flwr as fl
import numpy as np
from .model import build_model

class EnergyClient(fl.client.NumPyClient):
    def __init__(self, cid: int, data: dict, local_epochs: int):
        self.cid = cid
        self.data = data
        self.local_epochs = local_epochs
        self.model = build_model(seq_len=data["X_train"].shape[1])

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(
            self.data["X_train"], self.data["y_train"],
            epochs=self.local_epochs,
            batch_size=64,
            verbose=0
        )
        # return updated weights + num examples
        return self.model.get_weights(), len(self.data["X_train"]), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, mae = self.model.evaluate(self.data["X_val"], self.data["y_val"], verbose=0)
        return float(loss), len(self.data["X_val"]), {"mae": float(mae)}
