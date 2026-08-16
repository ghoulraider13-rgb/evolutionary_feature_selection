"""Unit tests for :mod:`ga_engine`."""

import random

import numpy as np
import pytest

import ga_engine
from ga_engine import MUTATION_RATE, POPULATION_SIZE, create_population, evolve


def count_ones(chromosome):
    return sum(chromosome)


class TestCreatePopulation:
    def test_dimensions(self):
        population = create_population(6, 4)

        assert len(population) == 6
        assert all(len(chrom) == 4 for chrom in population)

    def test_genes_are_binary_python_ints(self):
        population = create_population(5, 8)

        for chrom in population:
            assert isinstance(chrom, list)
            assert all(isinstance(gene, int) and gene in (0, 1) for gene in chrom)

    def test_empty_population(self):
        assert create_population(0, 5) == []

    def test_is_reproducible_under_a_seeded_numpy_generator(self):
        np.random.seed(123)
        first = create_population(4, 6)
        np.random.seed(123)
        second = create_population(4, 6)

        assert first == second

    def test_chromosomes_are_independent_objects(self):
        population = create_population(3, 3)
        population[0][0] = 1 - population[0][0]

        assert all(chrom is not population[0] for chrom in population[1:])


class TestEvolve:
    def test_zero_generations_is_a_no_op(self):
        population = create_population(4, 5)

        best_chrom, best_fitness, final_pop = evolve(
            population, generations=0, fitness_fn=count_ones
        )

        assert best_chrom is None
        assert best_fitness == 0.0
        assert final_pop == population

    def test_returns_the_best_chromosome_seen(self):
        random.seed(0)
        population = [[1, 1, 1], [1, 0, 0], [0, 0, 0], [0, 1, 0]]

        best_chrom, best_fitness, _ = evolve(
            population, generations=1, fitness_fn=count_ones, population_size=4
        )

        assert best_chrom == [1, 1, 1]
        assert best_fitness == 3

    def test_final_population_keeps_size_and_gene_count(self):
        random.seed(1)
        population = create_population(10, 7)

        _, _, final_pop = evolve(
            population, generations=3, fitness_fn=count_ones, population_size=10
        )

        assert len(final_pop) == 10
        assert all(len(chrom) == 7 for chrom in final_pop)
        assert all(gene in (0, 1) for chrom in final_pop for gene in chrom)

    def test_population_size_argument_resizes_the_next_generation(self):
        random.seed(2)
        population = create_population(4, 5)

        _, _, final_pop = evolve(
            population, generations=1, fitness_fn=count_ones, population_size=9
        )

        assert len(final_pop) == 9

    def test_zero_mutation_rate_keeps_children_within_parent_genes(self):
        random.seed(3)
        population = [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]

        _, _, final_pop = evolve(
            population,
            generations=1,
            fitness_fn=count_ones,
            population_size=4,
            mutation_rate=0.0,
        )

        # Only the two all-ones parents survive selection, so every child is
        # a crossover of identical parents.
        assert final_pop == [[1, 1, 1, 1]] * 4

    def test_full_mutation_rate_flips_every_gene(self):
        random.seed(4)
        population = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]

        _, _, final_pop = evolve(
            population,
            generations=1,
            fitness_fn=count_ones,
            population_size=4,
            mutation_rate=1.0,
        )

        assert final_pop == [[0, 0, 0, 0]] * 4

    def test_fitness_function_is_called_once_per_individual_per_generation(self):
        random.seed(5)
        calls = []

        def counting_fitness(chrom):
            calls.append(list(chrom))
            return count_ones(chrom)

        evolve(
            create_population(6, 4),
            generations=3,
            fitness_fn=counting_fitness,
            population_size=6,
        )

        assert len(calls) == 18

    def test_improves_or_matches_a_maximisation_objective(self):
        random.seed(6)
        population = create_population(POPULATION_SIZE, 12)

        _, best_fitness, final_pop = evolve(
            population, generations=15, fitness_fn=count_ones
        )
        initial_best = max(count_ones(chrom) for chrom in population)

        assert best_fitness >= initial_best
        assert max(count_ones(chrom) for chrom in final_pop) >= initial_best

    def test_is_deterministic_for_a_fixed_seed(self):
        population = create_population(8, 6)

        random.seed(42)
        first = evolve(population, generations=4, fitness_fn=count_ones, population_size=8)
        random.seed(42)
        second = evolve(population, generations=4, fitness_fn=count_ones, population_size=8)

        assert first == second

    def test_does_not_mutate_the_input_population(self):
        random.seed(7)
        population = create_population(6, 5)
        snapshot = [list(chrom) for chrom in population]

        evolve(population, generations=2, fitness_fn=count_ones, population_size=6)

        assert population == snapshot

    def test_final_population_can_be_fed_back_in(self):
        random.seed(8)
        _, _, first_pop = evolve(
            create_population(6, 5), generations=2, fitness_fn=count_ones, population_size=6
        )

        best_chrom, best_fitness, second_pop = evolve(
            first_pop, generations=2, fitness_fn=count_ones, population_size=6
        )

        assert best_chrom is not None
        assert best_fitness > 0
        assert len(second_pop) == 6

    def test_handles_ties_in_fitness_scores(self):
        random.seed(9)
        population = [[1, 0], [1, 0], [1, 0], [1, 0]]

        best_chrom, best_fitness, final_pop = evolve(
            population, generations=2, fitness_fn=lambda chrom: 1.0, population_size=4
        )

        assert best_chrom == [1, 0]
        assert best_fitness == 1.0
        assert len(final_pop) == 4

    def test_module_defaults(self):
        assert POPULATION_SIZE == 20
        assert MUTATION_RATE == pytest.approx(0.1)
        assert ga_engine.evolve.__defaults__[:2] == (POPULATION_SIZE, MUTATION_RATE)
