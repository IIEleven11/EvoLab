"""Vectorized crossover operators on two parent arrays of shape (children, genes)."""

import numpy as np


def single_point(a, b, rng, **_):
    n, length = a.shape
    if length < 2:
        return a.copy()
    cuts = rng.integers(1, length, size=(n, 1))
    return np.where(np.arange(length) < cuts, a, b)


def two_point(a, b, rng, **_):
    n, length = a.shape
    cuts = np.sort(rng.integers(0, length + 1, size=(n, 2)), axis=1)
    positions = np.arange(length)
    segment = (positions >= cuts[:, :1]) & (positions < cuts[:, 1:])
    return np.where(segment, b, a)


def uniform(a, b, rng, **_):
    return np.where(rng.random(a.shape) < 0.5, a, b)


def blend(a, b, rng, *, blend_alpha=0.25, **_):
    """BLX-alpha crossover; only meaningful for real-valued genomes."""
    u = rng.uniform(-blend_alpha, 1 + blend_alpha, size=a.shape)
    return a + u * (b - a)


def none(a, b, rng, **_):
    return a.copy()


CROSSOVER_METHODS = {
    "single_point": single_point,
    "two_point": two_point,
    "uniform": uniform,
    "blend": blend,
    "none": none,
}
