"""Entry point for the Evolutionary Feature Selector.

Runs three trials on the breast cancer dataset:
  1. Baseline — all features, no evolution.
  2. Midpoint — 5 generations of genetic-algorithm feature selection.
  3. Apex    — 10 additional generations (15 total).
"""

import sys
import warnings
from functools import partial

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from fitness import evaluate_fitness, load_dataset
from ga_engine import POPULATION_SIZE, create_population, evolve


def _configure_unicode_output() -> None:
    """Print emoji cleanly on Windows cp1252 consoles, where supported.

    ``reconfigure`` is unavailable when stdout/stderr are replaced by streams
    that are not :class:`io.TextIOWrapper` (pytest capture, some CI wrappers).
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError) as exc:
            print(
                f"Warning: could not switch output stream to UTF-8: {exc}",
                file=sys.stderr,
            )


def main() -> int:
    """Run the three trials and return a process exit code.

    Returns 0 when evolution matched or beat the baseline, 1 when it regressed.
    """
    _configure_unicode_output()

    # Hide only sklearn's noisy version/deprecation chatter; real warnings
    # (e.g. convergence or data issues) must stay visible.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    print("🚀 INITIALIZING EVOLUTIONARY FEATURE SELECTOR...")
    print("-" * 50)

    # ── Load dataset ────────────────────────────────────
    X_train, X_test, y_train, y_test, total_features = load_dataset()
    print(f"Dataset Loaded: {total_features} total features available.")
    print("-" * 50)

    # ── Trial 1: Baseline (Generation 0) ────────────────
    print("▶ TRIAL 1: BASELINE (No Evolution)")
    baseline_model = RandomForestClassifier(random_state=42)
    baseline_model.fit(X_train, y_train)
    baseline_preds = baseline_model.predict(X_test)
    trial_1_accuracy = accuracy_score(y_test, baseline_preds) * 100

    print(f"Features Used: {total_features} / {total_features}")
    print(f"Baseline Accuracy: {trial_1_accuracy:.2f}%\n")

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
    print("▶ TRIAL 2: MIDPOINT EVOLUTION (5 Generations)")
    best_chrom_5, trial_2_accuracy, current_population = evolve(
        current_population, generations=5, fitness_fn=fitness_fn
    )
    features_used_5 = int(np.sum(best_chrom_5))

    print(f"Features Retained: {features_used_5} / {total_features}")
    print(f"Midpoint Accuracy: {trial_2_accuracy:.2f}%\n")

    # ── Trial 3: Apex Evolution (Gen 15) ────────────────
    print("▶ TRIAL 3: APEX EVOLUTION (+10 Generations)")
    best_chrom_15, trial_3_accuracy, _ = evolve(
        current_population, generations=10, fitness_fn=fitness_fn
    )
    features_used_15 = int(np.sum(best_chrom_15))

    print(f"Features Retained: {features_used_15} / {total_features}")
    print(f"Apex Accuracy: {trial_3_accuracy:.2f}%\n")

    # ── Verification Dashboard ──────────────────────────
    print("=" * 50)
    print("🏆 FINAL EVOLUTION REPORT")
    print("=" * 50)

    if trial_3_accuracy > trial_1_accuracy:
        print("✅ EVOLUTION SUCCESSFUL!")
        print(
            f"The Genetic Algorithm improved accuracy from "
            f"{trial_1_accuracy:.2f}% to {trial_3_accuracy:.2f}%."
        )
        print(
            f"It achieved this while dropping "
            f"{total_features - features_used_15} unnecessary features!"
        )
    elif trial_3_accuracy == trial_1_accuracy:
        print("⚠️ EVOLUTION STAGNATED.")
        print(
            f"Accuracy remained at {trial_1_accuracy:.2f}%. However, it "
            f"optimised efficiency by dropping "
            f"{total_features - features_used_15} features."
        )
    else:
        print("❌ EVOLUTION FAILED.")
        print(
            "The model got trapped in a local minimum. "
            "Increase population size or mutation rate."
        )
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
