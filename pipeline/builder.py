
"""Builder Pattern for constructing virus diagnosis systems."""

from core.model import Model
from core.optimizer import Adam
from core.diagnosis_system import VirusDiagnosisSystem


class VirusModelBuilder:

    def __init__(self):
        self._model = None
        self._optimizer = None
        self._epochs = 300

    def set_model(self, model):
        if not isinstance(model, Model):
            raise TypeError("Model must implement Model")

        self._model = model
        return self

    def set_optimizer(self, optimizer):
        self._optimizer = optimizer
        return self

    def set_epochs(self, epochs):
        if epochs <= 0:
            raise ValueError("Epochs must be positive")

        self._epochs = epochs
        return self

    def build(self):
        if self._model is None:
            raise ValueError("A model must be selected")

        optimizer = self._optimizer or Adam(lr=0.05)

        return VirusDiagnosisSystem(
            model=self._model,
            optimizer=optimizer,
            epochs=self._epochs
        )
