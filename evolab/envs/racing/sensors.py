"""Range sensors measuring the distance to the track edge."""

import numpy as np

from evolab.envs.racing.track import Track


class RangeSensors:
    def __init__(self, count: int = 7, max_range: float = 180.0, step: float = 6.0):
        if count < 1 or max_range < step:
            raise ValueError("need at least one sensor and a range of at least one step")
        self.angles = np.linspace(-np.pi / 2, np.pi / 2, count) if count > 1 else np.zeros(1)
        self.max_range = max_range
        self.distances = np.arange(step, max_range + step / 2, step)

    def read(self, track: Track, x, y, heading) -> np.ndarray:
        """Readings in [0, 1] with shape (cars, sensors); 1 means nothing in range."""
        directions = heading[:, None] + self.angles
        points_x = x[:, None, None] + np.cos(directions)[:, :, None] * self.distances
        points_y = y[:, None, None] + np.sin(directions)[:, :, None] * self.distances
        off = ~track.on_road(points_x, points_y)
        first = np.where(off.any(axis=2), off.argmax(axis=2), len(self.distances) - 1)
        return self.distances[first] / self.max_range
