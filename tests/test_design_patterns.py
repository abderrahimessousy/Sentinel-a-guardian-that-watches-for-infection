
import numpy as np
import pytest

from core.diagnosis_system import VirusDiagnosisSystem
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.optimizer import Adam
from pipeline.builder import VirusModelBuilder
from pipeline.trainer import Trainer


def test_builder_creates_system():
    system = (
        VirusModelBuilder()
        .set_model(LogisticRegression())
        .build()
    )

    assert isinstance(system, VirusDiagnosisSystem)


def test_builder_configuration():
    system = (
        VirusModelBuilder()
        .set_model(NeuralNetwork(hidden_size=8))
        .set_optimizer(Adam(lr=0.02))
        .set_epochs(100)
        .build()
    )

    assert isinstance(system.model, NeuralNetwork)
    assert system.trainer.epochs == 100
    assert system.trainer.optimizer.lr == 0.02
    assert system.model.hidden_size == 8


def test_builder_without_model():
    with pytest.raises(ValueError):
        VirusModelBuilder().build()


def test_builder_invalid_epochs():
    with pytest.raises(ValueError):
        VirusModelBuilder().set_epochs(0)


def test_builder_invalid_model():
    with pytest.raises(TypeError):
        VirusModelBuilder().set_model("invalid")


def test_strategy_switch():
    trainer = Trainer(LogisticRegression())

    assert isinstance(trainer.model, LogisticRegression)

    trainer.set_strategy(NeuralNetwork())

    assert isinstance(trainer.model, NeuralNetwork)


def test_strategy_training():
    X = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ])

    y = np.array([0, 0, 1, 1])

    trainer = Trainer(
        LogisticRegression(),
        epochs=20
    )

    trainer.train(X, y, verbose=False)

    assert len(trainer.model.loss_history) == 20

    trainer.set_strategy(NeuralNetwork(hidden_size=4))
    trainer.train(X, y, verbose=False)

    assert len(trainer.model.loss_history) == 20
    assert trainer.model.predict(X).shape == (4,)


def test_optimizer_reset():
    optimizer = Adam()

    params = {"w": np.array([1.0])}
    grads = {"w": np.array([0.5])}

    optimizer.step(params, grads)

    assert optimizer.t == 1

    optimizer.reset()

    assert optimizer.t == 0
    assert optimizer.m == {}
    assert optimizer.v == {}


def test_system_strategy_switch():
    system = (
        VirusModelBuilder()
        .set_model(LogisticRegression())
        .build()
    )

    system.set_strategy(NeuralNetwork())

    assert isinstance(system.model, NeuralNetwork)
    assert system.model is system.trainer.model
