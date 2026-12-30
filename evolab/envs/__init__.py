"""Environment registry."""

from evolab.core.environment import Environment
from evolab.envs.maze.env import MazeEnvironment
from evolab.envs.racing.env import RacingEnvironment

ENVIRONMENTS: dict[str, type[Environment]] = {
    "maze": MazeEnvironment,
    "racing": RacingEnvironment,
}


def register_environment(name: str, environment: type[Environment]) -> None:
    ENVIRONMENTS[name] = environment


def create_environment(name: str, params: dict | None = None) -> Environment:
    if name not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {name!r}; choose from {sorted(ENVIRONMENTS)}")
    try:
        return ENVIRONMENTS[name](**(params or {}))
    except TypeError as error:
        raise ValueError(f"invalid parameters for environment {name!r}: {error}") from error
