"""Entry point for the Evolutionary Feature Selector.

Runs three trials on the breast cancer dataset:
  1. Baseline — all features, no evolution.
  2. Midpoint — 5 generations of genetic-algorithm feature selection.
  3. Apex    — 10 additional generations (15 total).
"""

import warnings
from functools import partial
from typing import Callable

import numpy as np

from fitness import evaluate_fitness, load_dataset
from ga_engine import POPULATION_SIZE, create_population, evolve
from utils import (
    configure_console,
    print_heading,
    print_rule,
    print_trial_result,
    train_and_score,
)


def run_evolution_trial(
    title: str,
    accuracy_label: str,
    population: list[list[int]],
    generations: int,
    fitness_fn: Callable[[list[int]], float],
    total_features: int,
) -> tuple[int, float, list[list[int]]]:
    """Evolve ``population`` for ``generations`` and report the outcome.

    Returns the number of features retained by the best chromosome, its
    accuracy, and the final generation.
    """
    print(title)
    best_chromosome, accuracy, population = evolve(
        population, generations=generations, fitness_fn=fitness_fn
    )
    features_used = int(np.sum(best_chromosome))

    print_trial_result(
        "Features Retained",
        features_used,
        total_features,
        accuracy_label,
        accuracy,
    )
    return features_used, accuracy, population


def main() -> None:
    # Ensure emoji / Unicode prints cleanly on Windows cp1252 consoles
    configure_console()

    warnings.filterwarnings("ignore")

    print("🚀 INITIALIZING EVOLUTIONARY FEATURE SELECTOR...")
    print_rule()

    # ── Load dataset ────────────────────────────────────
    X_train, X_test, y_train, y_test, total_features = load_dataset()
    print(f"Dataset Loaded: {total_features} total features available.")
    print_rule()

    # ── Trial 1: Baseline (Generation 0) ────────────────
    print("▶ TRIAL 1: BASELINE (No Evolution)")
    trial_1_accuracy = train_and_score(X_train, X_test, y_train, y_test)

    print_trial_result(
        "Features Used",
        total_features,
        total_features,
        "Baseline Accuracy",
        trial_1_accuracy,
    )

    # ── Bind the fitness function to the current split ──
    fitness_fn = partial(
        evaluate_fitness,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )

    # ── Initialise population ───────────────────────────
    current_population = create_population(POPULATION_SIZE, total_features)

    # ── Trial 2: Midpoint Evolution (Gen 5) ─────────────
    _, _, current_population = run_evolution_trial(
        "▶ TRIAL 2: MIDPOINT EVOLUTION (5 Generations)",
        "Midpoint Accuracy",
        current_population,
        generations=5,
        fitness_fn=fitness_fn,
        total_features=total_features,
    )

    # ── Trial 3: Apex Evolution (Gen 15) ────────────────
    features_used_15, trial_3_accuracy, _ = run_evolution_trial(
        "▶ TRIAL 3: APEX EVOLUTION (+10 Generations)",
        "Apex Accuracy",
        current_population,
        generations=10,
        fitness_fn=fitness_fn,
        total_features=total_features,
    )

    # ── Verification Dashboard ──────────────────────────
    print_heading("🏆 FINAL EVOLUTION REPORT")

    features_dropped = total_features - features_used_15

    if trial_3_accuracy > trial_1_accuracy:
        print("✅ EVOLUTION SUCCESSFUL!")
        print(
            f"The Genetic Algorithm improved accuracy from "
            f"{trial_1_accuracy:.2f}% to {trial_3_accuracy:.2f}%."
        )
        print(
            f"It achieved this while dropping "
            f"{features_dropped} unnecessary features!"
        )
    elif trial_3_accuracy == trial_1_accuracy:
        print("⚠️ EVOLUTION STAGNATED.")
        print(
            f"Accuracy remained at {trial_1_accuracy:.2f}%. However, it "
            f"optimised efficiency by dropping "
            f"{features_dropped} features."
        )
    else:
        print("❌ EVOLUTION FAILED.")
        print(
            "The model got trapped in a local minimum. "
            "Increase population size or mutation rate."
        )


if __name__ == "__main__":
    main()
