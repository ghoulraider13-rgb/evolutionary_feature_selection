"""Shared utilities for the Evolutionary Feature Selector.

Holds the pieces used by more than one module: the common random seed, console
setup, the train-and-score routine behind both the baseline and the GA fitness
function, and the console-reporting helpers.
"""

import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

RANDOM_STATE: int = 42
RULE_WIDTH: int = 50


def configure_console() -> None:
    """Make stdout/stderr tolerant of Unicode on cp1252 consoles."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def selected_indices(chromosome: list[int]) -> list[int]:
    """Return the feature indices kept by a binary chromosome."""
    return [i for i, val in enumerate(chromosome) if val == 1]


def train_and_score(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> float:
    """Fit a RandomForest and return its test accuracy as a percentage."""
    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return accuracy_score(y_test, preds) * 100


def print_rule(char: str = "-") -> None:
    """Print a horizontal separator."""
    print(char * RULE_WIDTH)


def print_heading(title: str) -> None:
    """Print a title framed by heavy separators."""
    print_rule("=")
    print(title)
    print_rule("=")


def print_trial_result(
    features_label: str,
    features_used: int,
    total_features: int,
    accuracy_label: str,
    accuracy: float,
) -> None:
    """Print the feature count / accuracy pair reported by every trial."""
    print(f"{features_label}: {features_used} / {total_features}")
    print(f"{accuracy_label}: {accuracy:.2f}%\n")
