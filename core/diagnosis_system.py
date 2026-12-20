
"""Virus diagnosis system built using the Builder Pattern."""

from core.clinical_predictor import ClinicalPredictor
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator


class VirusDiagnosisSystem:

    def __init__(self, model, optimizer, epochs):
        self.trainer = Trainer(model, optimizer, epochs)
        self.evaluator = Evaluator()

    @property
    def model(self):
        return self.trainer.model

    def set_strategy(self, model, optimizer=None):
        self.trainer.set_strategy(model, optimizer)

    def train(self, X_train, y_train):
        return self.trainer.train(X_train, y_train)

    def evaluate(self, X_test, y_test):
        return self.evaluator.evaluate(
            self.model, X_test, y_test
        )

    def create_predictor(self, scaler, feature_names):
        return ClinicalPredictor(
            self.model,
            scaler=scaler,
            feature_names=feature_names
        )
