"""Maze agent controllers. Both evolve one preferred direction per cell."""

import numpy as np

from evolab.core.genome import IntegerGenome
from evolab.envs.maze.generator import Maze


class Controller:
    def __init__(self, maze: Maze):
        self.maze = maze
        self.genome = IntegerGenome(maze.cells, 4)


class ReactiveController(Controller):
    """Memoryless: always moves in the gene's direction, even into a wall.

    The landscape is highly deceptive, which makes it a good test of premature convergence.
    """

    remembers = False

    def act(self, genomes, agents, positions, visited) -> np.ndarray:
        """Target cell of each agent, or -1 on hitting a wall."""
        return self.maze.neighbours[positions, genomes[agents, positions]]


class ExplorerController(Controller):
    """Remembers visited cells and never walks into a wall.

    It takes the first open, unvisited direction clockwise from the gene's preference, and
    backtracks (handled by the simulation) out of dead ends.
    """

    remembers = True

    def act(self, genomes, agents, positions, visited) -> np.ndarray:
        """Unvisited target cell of each agent, or -1 when it has to backtrack."""
        order = (genomes[agents, positions][:, None] + np.arange(4)) % 4
        targets = self.maze.neighbours[positions[:, None], order]
        fresh = (targets >= 0) & ~visited[agents[:, None], targets]
        first = fresh.argmax(axis=1)
        return np.where(fresh.any(axis=1), targets[np.arange(len(agents)), first], -1)


CONTROLLERS = {"explorer": ExplorerController, "reactive": ReactiveController}
