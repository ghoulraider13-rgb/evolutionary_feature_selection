"""Genetic Algorithm engine for binary feature selection.

Provides population initialisation, tournament-style selection, single-point
crossover, and bit-flip mutation.  The engine is dataset-agnostic — callers
inject a fitness function at evolution time.
"""

import math
import random
from typing import Callable

import numpy as np

# ----- GA hyper-parameters (module-level defaults) -----
POPULATION_SIZE: int = 20
MUTATION_RATE: float = 0.1


def create_population(size: int, length: int) -> list[list[int]]:
    """Create an initial random population of binary chromosomes.

    Parameters
    ----------
    size : int
        Number of individuals in the population.
    length : int
        Length of each chromosome (= number of features).

    Returns
    -------
    list[list[int]]
        A population of binary chromosomes.
    """
    if size < 2:
        raise ValueError(f"size must be >= 2; got {size}")
    if length < 1:
        raise ValueError(f"length must be >= 1; got {length}")
    return [np.random.randint(2, size=length).tolist() for _ in range(size)]


def evolve(
    population: list[list[int]],
    generations: int,
    fitness_fn: Callable[[list[int]], float],
    population_size: int = POPULATION_SIZE,
    mutation_rate: float = MUTATION_RATE,
) -> tuple[list[int], float, list[list[int]]]:
    """Run the genetic algorithm for a fixed number of generations.

    Parameters
    ----------
    population : list[list[int]]
        Current population of binary chromosomes.
    generations : int
        Number of generations to evolve.
    fitness_fn : Callable[[list[int]], float]
        A function that accepts a chromosome and returns a fitness score.
    population_size : int
        Target population size for each generation.
    mutation_rate : float
        Per-gene probability of a bit-flip mutation.

    Returns
    -------
    best_chromosome : list[int]
        The highest-fitness chromosome observed across all generations.
    best_fitness : float
        Its fitness score.
    population : list[list[int]]
        The final generation (can be fed back into another ``evolve`` call).

    Raises
    ------
    ValueError
        If the arguments or the population are invalid, or if ``fitness_fn``
        returns a non-finite score.
    RuntimeError
        If no best chromosome could be determined.
    """
    if generations < 1:
        raise ValueError(f"generations must be >= 1; got {generations}")
    if population_size < 2:
        raise ValueError(f"population_size must be >= 2; got {population_size}")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError(f"mutation_rate must be in [0, 1]; got {mutation_rate}")
    if not population:
        raise ValueError("population must contain at least one chromosome")

    num_genes = len(population[0])
    if num_genes < 1:
        raise ValueError("chromosomes must contain at least one gene")
    if any(len(chrom) != num_genes for chrom in population):
        raise ValueError(
            f"all chromosomes must have length {num_genes}; population is ragged"
        )

    best_chromosome: list[int] | None = None
    best_fitness = float("-inf")

    for generation in range(generations):
        # 1. Evaluate fitness
        fitness_scores = [fitness_fn(chrom) for chrom in population]
        if any(not math.isfinite(score) for score in fitness_scores):
            raise ValueError(
                f"fitness_fn returned a non-finite score in generation "
                f"{generation}: {fitness_scores}"
            )

        # Track the global best
        max_fitness = max(fitness_scores)
        if max_fitness > best_fitness:
            best_fitness = max_fitness
            best_chromosome = list(population[fitness_scores.index(max_fitness)])

        # 2. Selection — keep top 50 %
        ranked = sorted(
            range(len(population)),
            key=lambda i: fitness_scores[i],
            reverse=True,
        )
        parents = [population[i] for i in ranked[: max(2, population_size // 2)]]

        # 3. Crossover & mutation
        next_generation: list[list[int]] = []
        while len(next_generation) < population_size:
            p1 = random.choice(parents)
            p2 = random.choice(parents)

            # Single-point crossover
            crossover_point = random.randint(1, num_genes - 1) if num_genes > 1 else 1
            child = p1[:crossover_point] + p2[crossover_point:]

            # Bit-flip mutation
            for i in range(num_genes):
                if random.random() < mutation_rate:
                    child[i] = 1 - child[i]

            next_generation.append(child)

        population = next_generation

    if best_chromosome is None:
        raise RuntimeError(
            "evolution finished without a best chromosome; "
            "fitness_fn produced no usable scores"
        )

    return best_chromosome, best_fitness, population
