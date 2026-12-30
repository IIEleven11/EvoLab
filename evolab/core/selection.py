"""Parent selection strategies. Each returns ``count`` indices into the population."""

import numpy as np


def tournament(fitness, count, rng, *, tournament_size=3, **_):
    entrants = rng.integers(0, len(fitness), size=(count, tournament_size))
    winners = np.argmax(fitness[entrants], axis=1)
    return entrants[np.arange(count), winners]


def roulette(fitness, count, rng, **_):
    """Fitness-proportionate selection, shifted so negative fitness is supported."""
    weights = fitness - fitness.min()
    total = weights.sum()
    if total <= 0:
        return rng.integers(0, len(fitness), size=count)
    return rng.choice(len(fitness), size=count, p=weights / total)


def rank(fitness, count, rng, *, rank_pressure=1.7, **_):
    """Linear ranking: the best individual expects ``rank_pressure`` offspring slots."""
    n = len(fitness)
    if n == 1:
        return np.zeros(count, dtype=int)
    order = np.argsort(fitness, kind="stable")
    ranks = np.arange(n)
    probabilities = (2 - rank_pressure + 2 * (rank_pressure - 1) * ranks / (n - 1)) / n
    return order[rng.choice(n, size=count, p=probabilities / probabilities.sum())]


SELECTION_METHODS = {"tournament": tournament, "roulette": roulette, "rank": rank}
