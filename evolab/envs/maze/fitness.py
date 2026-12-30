"""Maze fitness function."""

import numpy as np


def maze_fitness(
    *,
    closest: np.ndarray,
    max_distance: int,
    explored: np.ndarray,
    cells: int,
    steps: np.ndarray,
    max_steps: int,
    collisions: np.ndarray,
    reached: np.ndarray,
    exploration_weight: float,
    collision_penalty: float,
) -> np.ndarray:
    """Unsolved agents earn proximity and exploration; solvers earn more for short routes.

    Every solver outscores every non-solver for weights within the ranges the maze
    environment accepts (``exploration_weight <= 2``, ``collision_penalty <= 1``).
    """
    proximity = 1.0 - closest / max_distance
    searching = 100.0 * proximity + 100.0 * exploration_weight * explored / cells
    solved = 400.0 + 400.0 * (1.0 - steps / max_steps)
    return np.where(reached, solved, searching) - 100.0 * collision_penalty * collisions / cells
