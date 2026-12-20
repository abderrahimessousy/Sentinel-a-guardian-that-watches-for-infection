
"""VirusDiag - full pipeline using Builder and Strategy Patterns."""

import os
import sys

from app.api import run_server
from app.interface_clinique import run_interface
from core.dataset import PatientDataset
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.optimizer import Adam
from pipeline.builder import VirusModelBuilder


DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "patient_data.csv"
)


def main():

    # 1. Load dataset
    dataset = PatientDataset(DATA)
    X_train, X_test, y_train, y_test = dataset.split()

    print(
        f"{len(dataset)} patients | "
        f"{len(dataset.feature_names)} features | "
        f"{len(y_train)} train / {len(y_test)} test\n"
    )

    # 2. Builder Pattern
    systems = {
        "LogisticRegression": (
            VirusModelBuilder()
            .set_model(LogisticRegression())
            .set_optimizer(Adam(lr=0.05))
            .set_epochs(300)
            .build()
        ),

        "NeuralNetwork": (
            VirusModelBuilder()
            .set_model(NeuralNetwork(hidden_size=16))
            .set_optimizer(Adam(lr=0.02))
            .set_epochs(400)
            .build()
        ),
    }

    # 3. Training using Strategy Pattern
    print("Training (Builder + Strategy):")

    for name, system in systems.items():
        system.train(X_train, y_train)

    # 4. Evaluation
    print("\nEvaluation:")

    for name, system in systems.items():
        results = system.evaluate(X_test, y_test)
        system.evaluator.report(name, results)

    # 5. Clinical diagnosis
    print("\nDiagnosis:")

    patient = {
        "age": 62,
        "temperature": 38.6,
        "cough": 1,
        "fatigue": 1,
        "oxygen_saturation": 92.5,
        "loss_smell": 1,
        "contact_infected": 1,
        "heart_rate": 98
    }

    healthy = {
        "age": 25,
        "temperature": 36.8,
        "cough": 0,
        "fatigue": 0,
        "oxygen_saturation": 98.5,
        "loss_smell": 0,
        "contact_infected": 0,
        "heart_rate": 70
    }

    predictors = {}

    for name, system in systems.items():

        predictors[name] = system.create_predictor(
            scaler=dataset.scaler,
            feature_names=dataset.feature_names
        )

        for label, p in (
            ("symptomatic", patient),
            ("healthy-looking", healthy)
        ):
            print(
                f"  {name:<20} {label:<16} -> "
                f"{predictors[name].diagnose(p)} "
                f"(p={predictors[name].probability(p):.2f})"
            )

    # 6. Clinical interface or API
    predictor = predictors["LogisticRegression"]

    if "--cli" in sys.argv:
        run_interface(predictor)

    elif "--api" in sys.argv:
        run_server(predictor)


if __name__ == "__main__":
    main()
