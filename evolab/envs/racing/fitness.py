"""Racing fitness function."""

import numpy as np


def racing_fitness(
    *,
    progress: np.ndarray,
    finished: np.ndarray,
    finish_time: np.ndarray,
    max_time: float,
    collisions: np.ndarray,
    collision_penalty: float,
) -> np.ndarray:
    """Distance covered first; finishers additionally earn more the faster they were.

    ``progress`` is the fraction of the race distance covered (negative if driving backwards).
    """
    time_bonus = np.where(finished, 1000.0 * (1.0 - finish_time / max_time), 0.0)
    return 1000.0 * np.minimum(progress, 1.0) + time_bonus - collision_penalty * collisions
