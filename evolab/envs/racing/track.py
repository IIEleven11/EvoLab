"""Closed race tracks with a precomputed lookup grid for fast collision and progress queries."""

from functools import lru_cache

import numpy as np

WORLD_WIDTH, WORLD_HEIGHT = 1000, 700
CELL = 3.0
SPACING = 5.0

TRACKS = {
    "oval": [
        (200, 150), (500, 120), (800, 150), (900, 350),
        (800, 550), (500, 580), (200, 550), (100, 350),
    ],
    "circuit": [
        (150, 120), (450, 100), (600, 200), (750, 100), (900, 180), (870, 380),
        (700, 420), (850, 560), (650, 620), (450, 480), (250, 600), (100, 450),
    ],
    "hairpin": [
        (120, 120), (500, 100), (880, 120), (890, 300), (600, 290), (420, 340),
        (600, 420), (880, 430), (870, 590), (500, 610), (130, 580), (100, 350),
    ],
}  # fmt: skip


def random_control_points(seed: int, count: int = 12) -> list[tuple[float, float]]:
    """A star-shaped (therefore non self-intersecting) loop around the world centre."""
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * (np.arange(count) + rng.uniform(-0.2, 0.2, count)) / count
    radii = rng.uniform(0.6, 1.0, count)
    x = WORLD_WIDTH / 2 + 420 * radii * np.cos(angles)
    y = WORLD_HEIGHT / 2 + 290 * radii * np.sin(angles)
    return list(zip(x.tolist(), y.tolist()))


def _catmull_rom(points: np.ndarray, samples: int = 40) -> np.ndarray:
    t = np.linspace(0, 1, samples, endpoint=False)[:, None]
    segments = []
    for i in range(len(points)):
        p0, p1, p2, p3 = (points[(i + k - 1) % len(points)] for k in range(4))
        segments.append(
            0.5
            * (
                2 * p1
                + (p2 - p0) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (3 * p1 - p0 - 3 * p2 + p3) * t**3
            )
        )
    return np.concatenate(segments)


def _resample(curve: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([curve, curve[:1]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    targets = np.linspace(0, arc[-1], int(arc[-1] // spacing), endpoint=False)
    return np.stack([np.interp(targets, arc, closed[:, k]) for k in range(2)], axis=1)


class Track:
    """Centreline plus grids giving, for any point, distance to and index along it."""

    def __init__(self, control_points, width: float):
        if width <= 0:
            raise ValueError("track width must be positive")
        self.width = width
        self.centerline = _resample(_catmull_rom(np.asarray(control_points, float)), SPACING)
        columns, rows = int(WORLD_WIDTH / CELL) + 1, int(WORLD_HEIGHT / CELL) + 1
        xs, ys = np.arange(columns) * CELL, np.arange(rows) * CELL
        self.distance = np.empty((rows, columns), dtype=np.float32)
        self.index = np.empty((rows, columns), dtype=np.int32)
        dx2 = (xs[:, None] - self.centerline[:, 0]) ** 2
        for row, y in enumerate(ys):
            squared = dx2 + (y - self.centerline[:, 1]) ** 2
            self.index[row] = np.argmin(squared, axis=1)
            self.distance[row] = np.sqrt(squared[np.arange(columns), self.index[row]])
        self.road = self.distance <= width / 2
        # The world border is always a wall.
        self.road[[0, -1], :] = False
        self.road[:, [0, -1]] = False

    def __len__(self):
        return len(self.centerline)

    def _cells(self, x, y):
        rows, columns = self.road.shape
        column = np.clip(np.rint(x / CELL).astype(int), 0, columns - 1)
        row = np.clip(np.rint(y / CELL).astype(int), 0, rows - 1)
        return row, column

    def on_road(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.road[self._cells(x, y)]

    def nearest_index(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.index[self._cells(x, y)]

    def start_pose(self) -> tuple[float, float, float]:
        (x, y), (nx, ny) = self.centerline[0], self.centerline[1]
        return float(x), float(y), float(np.arctan2(ny - y, nx - x))


@lru_cache(maxsize=16)
def load_track(name: str, width: float, seed: int = 0) -> Track:
    if name == "random":
        return Track(random_control_points(seed), width)
    if name not in TRACKS:
        raise ValueError(f"unknown track {name!r}; choose from {sorted(TRACKS) + ['random']}")
    return Track(TRACKS[name], width)
