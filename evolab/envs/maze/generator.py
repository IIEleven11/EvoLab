"""Grid mazes stored as a neighbour table."""

from dataclasses import dataclass

import numpy as np

# Direction indices are N, E, S, W.
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def opposite(direction: int) -> int:
    return (direction + 2) % 4


@dataclass
class Maze:
    width: int
    height: int
    # neighbours[cell, direction] is the reachable cell, or -1 when a wall is in the way.
    neighbours: np.ndarray

    @property
    def cells(self) -> int:
        return self.width * self.height

    def coords(self, cell: int) -> tuple[int, int]:
        return cell % self.width, cell // self.width

    def manhattan(self, goal: int) -> np.ndarray:
        cells = np.arange(self.cells)
        gx, gy = self.coords(goal)
        return np.abs(cells % self.width - gx) + np.abs(cells // self.width - gy)


def _adjacent(width, height, cell, direction):
    x, y = cell % width, cell // width
    dx, dy = DIRECTIONS[direction]
    nx, ny = x + dx, y + dy
    if 0 <= nx < width and 0 <= ny < height:
        return ny * width + nx
    return -1


def generate_maze(width: int, height: int, seed: int = 0, braid: float = 0.0) -> Maze:
    """Carve a perfect maze depth-first, then open ``braid`` of the dead ends to add loops."""
    if width < 2 or height < 2:
        raise ValueError("maze must be at least 2x2")
    if not 0.0 <= braid <= 1.0:
        raise ValueError("braid must be in [0, 1]")
    rng = np.random.default_rng(seed)
    neighbours = np.full((width * height, 4), -1, dtype=np.int32)

    def connect(cell, direction, other):
        neighbours[cell, direction] = other
        neighbours[other, opposite(direction)] = cell

    visited = np.zeros(width * height, dtype=bool)
    visited[0] = True
    stack = [0]
    while stack:
        cell = stack[-1]
        options = [
            (d, other)
            for d in range(4)
            if (other := _adjacent(width, height, cell, d)) >= 0 and not visited[other]
        ]
        if not options:
            stack.pop()
            continue
        direction, other = options[rng.integers(len(options))]
        connect(cell, direction, other)
        visited[other] = True
        stack.append(other)

    for cell in range(width * height):
        if np.sum(neighbours[cell] >= 0) != 1 or rng.random() >= braid:
            continue
        closed = [
            (d, other)
            for d in range(4)
            if neighbours[cell, d] < 0 and (other := _adjacent(width, height, cell, d)) >= 0
        ]
        if closed:
            direction, other = closed[rng.integers(len(closed))]
            connect(cell, direction, other)
    return Maze(width, height, neighbours)
