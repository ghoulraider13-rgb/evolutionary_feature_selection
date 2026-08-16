"""Unit tests for :mod:`main`.

The dataset and the GA are stubbed out so the entry point can be exercised
without training any models.
"""

import io
import sys

import numpy as np
import pytest

import main as main_module


def run_main() -> str:
    """Run ``main`` against real text streams and return everything printed.

    ``main`` calls ``sys.stdout.reconfigure``, which pytest's capture object
    does not provide, so genuine ``TextIOWrapper`` instances are installed for
    the duration of the call.
    """
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = stream
    sys.stderr = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    try:
        main_module.main()
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr

    stream.flush()
    return stream.buffer.getvalue().decode("utf-8")


@pytest.fixture
def stub_pipeline(monkeypatch):
    """Stub the dataset loader and GA so ``main`` runs instantly.

    Returns a setter that controls the accuracies reported by the two
    ``evolve`` calls and records the arguments they receive.
    """
    y = np.array([0, 0, 1, 1])
    X = np.column_stack([y.astype(float), y.astype(float)])
    monkeypatch.setattr(main_module, "load_dataset", lambda: (X, X, y, y, 2))
    monkeypatch.setattr(
        main_module, "create_population", lambda size, length: [[1] * length] * size
    )

    class StubModel:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(X.shape[0])

    monkeypatch.setattr(main_module, "RandomForestClassifier", StubModel)

    calls = []

    def configure(
        midpoint_accuracy,
        apex_accuracy,
        baseline_accuracy=100.0,
        apex_chromosome=(1, 0),
    ):
        monkeypatch.setattr(
            main_module, "accuracy_score", lambda *args: baseline_accuracy / 100
        )

        results = [
            ([1, 1], midpoint_accuracy, [[1, 1]]),
            (list(apex_chromosome), apex_accuracy, [[1, 0]]),
        ]

        def fake_evolve(population, generations, fitness_fn):
            calls.append({"population": population, "generations": generations,
                          "fitness_fn": fitness_fn})
            return results[len(calls) - 1]

        monkeypatch.setattr(main_module, "evolve", fake_evolve)
        return calls

    return configure


def test_reports_success_when_accuracy_improves(stub_pipeline):
    stub_pipeline(midpoint_accuracy=99.0, apex_accuracy=100.0, baseline_accuracy=90.0)

    out = run_main()

    assert "EVOLUTION SUCCESSFUL!" in out
    assert "improved accuracy from 90.00% to 100.00%" in out
    assert "dropping 1 unnecessary features" in out


def test_reports_stagnation_when_accuracy_is_unchanged(stub_pipeline):
    stub_pipeline(midpoint_accuracy=100.0, apex_accuracy=100.0)

    out = run_main()

    assert "EVOLUTION STAGNATED." in out
    assert "optimised efficiency by dropping 1 features" in out


def test_reports_failure_when_accuracy_regresses(stub_pipeline):
    stub_pipeline(midpoint_accuracy=50.0, apex_accuracy=10.0)

    out = run_main()

    assert "EVOLUTION FAILED." in out
    assert "local minimum" in out


def test_runs_the_expected_generation_schedule(stub_pipeline):
    calls = stub_pipeline(midpoint_accuracy=90.0, apex_accuracy=95.0)

    run_main()

    assert [call["generations"] for call in calls] == [5, 10]
    # The second trial continues from the population returned by the first.
    assert calls[1]["population"] == [[1, 1]]


def test_bound_fitness_function_only_needs_a_chromosome(stub_pipeline):
    calls = stub_pipeline(midpoint_accuracy=90.0, apex_accuracy=95.0)

    run_main()
    fitness_fn = calls[0]["fitness_fn"]

    assert fitness_fn([0, 0]) == 0.0
    assert fitness_fn([1, 1]) == 100.0


def test_prints_baseline_and_trial_sections(stub_pipeline):
    stub_pipeline(midpoint_accuracy=90.0, apex_accuracy=95.0)

    out = run_main()

    assert "Dataset Loaded: 2 total features available." in out
    assert "TRIAL 1: BASELINE (No Evolution)" in out
    assert "Features Used: 2 / 2" in out
    assert "Midpoint Accuracy: 90.00%" in out
    assert "Apex Accuracy: 95.00%" in out
    assert "Features Retained: 1 / 2" in out
