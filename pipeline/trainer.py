
"""Trainer implementing the Strategy Pattern."""

from core.model import Model
from core.optimizer import Adam


class Trainer:

    def __init__(self, model, optimizer=None, epochs=300):
        self.optimizer = optimizer or Adam(lr=0.05)
        self.epochs = epochs
        self.set_strategy(model)

    def set_strategy(self, model, optimizer=None):
        if not isinstance(model, Model):
            raise TypeError("Invalid model strategy")

        self.model = model

        if optimizer is not None:
            self.optimizer = optimizer

        self.optimizer.reset()

    def train(self, X_train, y_train, verbose=True):
        self.optimizer.reset()

        self.model.fit(
            X_train,
            y_train,
            self.optimizer,
            self.epochs
        )

        if verbose:
            h = self.model.loss_history
            print(
                f"  [{type(self.model).__name__}] "
                f"loss: {h[0]:.4f} -> {h[-1]:.4f}"
            )

        return self.model
