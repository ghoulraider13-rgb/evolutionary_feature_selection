"""Unit tests for :mod:`fitness`."""

import numpy as np
import pytest

from fitness import evaluate_fitness, load_dataset


class TestLoadDataset:
    def test_returns_consistent_shapes_and_feature_count(self):
        X_train, X_test, y_train, y_test, total_features = load_dataset()

        assert total_features == X_train.shape[1] == X_test.shape[1] == 30
        assert X_train.shape[0] == y_train.shape[0]
        assert X_test.shape[0] == y_test.shape[0]
        assert X_train.shape[0] + X_test.shape[0] == 569

    @pytest.mark.parametrize("test_size", [0.1, 0.25, 0.5])
    def test_test_size_controls_split_proportion(self, test_size):
        X_train, X_test, _, _, _ = load_dataset(test_size=test_size)

        total = X_train.shape[0] + X_test.shape[0]
        assert X_test.shape[0] == pytest.approx(total * test_size, abs=1)

    def test_same_random_state_is_reproducible(self):
        first = load_dataset(random_state=7)
        second = load_dataset(random_state=7)

        for a, b in zip(first[:4], second[:4]):
            np.testing.assert_array_equal(a, b)

    def test_different_random_state_changes_split(self):
        _, _, y_train_a, _, _ = load_dataset(random_state=1)
        _, _, y_train_b, _, _ = load_dataset(random_state=2)

        assert not np.array_equal(y_train_a, y_train_b)

    def test_labels_are_binary(self):
        _, _, y_train, y_test, _ = load_dataset()

        assert set(np.unique(y_train)) <= {0, 1}
        assert set(np.unique(y_test)) <= {0, 1}


class TestEvaluateFitness:
    def test_empty_chromosome_scores_zero(self, toy_split):
        X_train, X_test, y_train, y_test = toy_split

        assert evaluate_fitness([0, 0, 0], X_train, X_test, y_train, y_test) == 0.0

    def test_empty_chromosome_does_not_train_a_model(self, toy_split, monkeypatch):
        import fitness

        def boom(*args, **kwargs):  # pragma: no cover - must never run
            raise AssertionError("model should not be constructed")

        monkeypatch.setattr(fitness, "RandomForestClassifier", boom)

        assert evaluate_fitness([0, 0, 0], *toy_split) == 0.0

    def test_score_is_a_percentage(self, toy_split):
        score = evaluate_fitness([1, 1, 1], *toy_split)

        assert 0.0 <= score <= 100.0

    def test_perfectly_separable_feature_scores_full_marks(self, toy_split):
        assert evaluate_fitness([1, 0, 0], *toy_split) == 100.0

    def test_signal_feature_beats_noise_only_subset(self):
        # Train and test sets share the signal column but get independent
        # noise, so noise-only subsets cannot generalise.
        rng = np.random.default_rng(1)
        y = np.repeat([0, 1], 25)
        signal = y.astype(float) * 10.0
        X_train = np.column_stack([signal, rng.normal(size=(50, 2))])
        X_test = np.column_stack([signal, rng.normal(size=(50, 2))])

        with_signal = evaluate_fitness([1, 0, 0], X_train, X_test, y, y)
        noise_only = evaluate_fitness([0, 1, 1], X_train, X_test, y, y)

        assert with_signal == 100.0
        assert with_signal > noise_only

    def test_only_selected_columns_are_passed_to_the_model(self, toy_split, monkeypatch):
        import fitness

        seen = {}

        class SpyModel:
            def __init__(self, *args, **kwargs):
                pass

            def fit(self, X, y):
                seen["train_shape"] = X.shape

            def predict(self, X):
                seen["test_shape"] = X.shape
                return np.zeros(X.shape[0])

        monkeypatch.setattr(fitness, "RandomForestClassifier", SpyModel)
        evaluate_fitness([1, 0, 1], *toy_split)

        assert seen["train_shape"][1] == 2
        assert seen["test_shape"][1] == 2

    def test_is_deterministic_for_a_fixed_seed(self, toy_split):
        args = ([1, 1, 1], *toy_split)

        assert evaluate_fitness(*args, random_state=3) == evaluate_fitness(
            *args, random_state=3
        )

    def test_accepts_numpy_chromosomes(self, toy_split):
        assert evaluate_fitness(np.array([1, 0, 0]), *toy_split) == 100.0

    def test_all_zero_numpy_chromosome_scores_zero(self, toy_split):
        assert evaluate_fitness(np.zeros(3, dtype=int), *toy_split) == 0.0
