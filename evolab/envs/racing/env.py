"""Autonomous racing environment."""

from typing import ClassVar

import numpy as np

from evolab.core.environment import Environment, Evaluation, Simulation
from evolab.envs.racing.fitness import racing_fitness
from evolab.envs.racing.network import NeuralController
from evolab.envs.racing.physics import CarModel
from evolab.envs.racing.sensors import RangeSensors
from evolab.envs.racing.track import load_track


class RacingEnvironment(Environment):
    """Cars start together (without interacting) and drive ``laps`` laps of a track."""

    ga_defaults: ClassVar[dict] = {
        "population_size": 100,
        "mutation_rate": 0.1,
        "mutation_scale": 0.5,
        "max_generations": 50,
    }

    def __init__(
        self,
        track: str = "circuit",
        track_seed: int = 0,
        track_width: float = 70.0,
        laps: int = 1,
        max_time: float = 45.0,
        dt: float = 0.05,
        sensors: int = 7,
        sensor_range: float = 180.0,
        hidden: list[int] | None = None,
        max_collisions: int = 1,
        collision_penalty: float = 50.0,
        stall_time: float = 3.0,
    ):
        if laps < 1 or max_time <= 0 or not 0 < dt <= 0.1 or max_collisions < 1 or stall_time <= 0:
            raise ValueError(
                "laps, max_time, max_collisions and stall_time must be positive; dt in (0, 0.1]"
            )
        self.track = load_track(track, float(track_width), track_seed)
        self.laps = laps
        self.max_time = max_time
        self.dt = dt
        self.max_collisions = max_collisions
        self.collision_penalty = collision_penalty
        self.stall_time = stall_time
        self.car = CarModel()
        self.sensors = RangeSensors(sensors, sensor_range)
        hidden = [8] if hidden is None else list(hidden)
        self.controller = NeuralController([sensors + 1, *hidden, 2])
        self.genome = self.controller.genome

    def simulate(self, genomes):
        return RacingSimulation(self, genomes)


class RacingSimulation(Simulation):
    def __init__(self, env: RacingEnvironment, genomes: np.ndarray):
        self.env = env
        n = len(genomes)
        self.layers = env.controller.unpack(genomes)
        x, y, heading = env.track.start_pose()
        self.ticks = 0
        self.x = np.full(n, x)
        self.y = np.full(n, y)
        self.heading = np.full(n, heading)
        self.speed = np.zeros(n)
        self.active = np.ones(n, dtype=bool)
        self.finished = np.zeros(n, dtype=bool)
        self.finish_time = np.full(n, env.max_time, dtype=float)
        self.collisions = np.zeros(n, dtype=int)
        self.index = np.zeros(n, dtype=int)
        self.progress = np.zeros(n, dtype=int)
        self.best_progress = np.zeros(n, dtype=int)
        self.last_advance = np.zeros(n)
        self.distance = np.zeros(n)
        self.max_ticks = round(env.max_time / env.dt)

    @property
    def time(self) -> float:
        return self.ticks * self.env.dt

    @property
    def done(self):
        return self.ticks >= self.max_ticks or not self.active.any()

    def step(self):
        if self.done:
            return
        env = self.env
        track = env.track
        cars = np.flatnonzero(self.active)
        x, y, heading, speed = (a[cars] for a in (self.x, self.y, self.heading, self.speed))

        readings = env.sensors.read(track, x, y, heading)
        inputs = np.column_stack([readings, speed / env.car.max_speed])
        layers = [(weights[cars], biases[cars]) for weights, biases in self.layers]
        outputs = env.controller.forward(layers, inputs)
        new_x, new_y, heading, speed = env.car.advance(
            x, y, heading, speed, outputs[:, 0], outputs[:, 1], env.dt
        )
        self.ticks += 1

        # A colliding car is stopped at its last legal position and may retry.
        crashed = ~track.on_road(new_x, new_y)
        new_x = np.where(crashed, x, new_x)
        new_y = np.where(crashed, y, new_y)
        speed = np.where(crashed, 0.0, speed)
        self.collisions[cars] += crashed
        self.distance[cars] += np.hypot(new_x - x, new_y - y)
        self.x[cars], self.y[cars] = new_x, new_y
        self.heading[cars], self.speed[cars] = heading, speed

        index = track.nearest_index(new_x, new_y)
        count = len(track)
        delta = (index - self.index[cars] + count // 2) % count - count // 2
        self.index[cars] = index
        self.progress[cars] += delta
        advanced = self.progress[cars] > self.best_progress[cars]
        self.best_progress[cars] = np.maximum(self.best_progress[cars], self.progress[cars])
        self.last_advance[cars[advanced]] = self.time

        finished = self.progress[cars] >= count * env.laps
        self.finished[cars[finished]] = True
        self.finish_time[cars[finished]] = self.time

        out = self.collisions[cars] >= env.max_collisions
        stalled = self.time - self.last_advance[cars] >= env.stall_time
        self.active[cars[finished | out | stalled]] = False

    def result(self):
        env = self.env
        progress = self.progress / (len(env.track) * env.laps)
        fitness = racing_fitness(
            progress=progress,
            finished=self.finished,
            finish_time=self.finish_time,
            max_time=env.max_time,
            collisions=self.collisions,
            collision_penalty=env.collision_penalty,
        )
        elapsed = np.where(self.finished, self.finish_time, self.time)
        return Evaluation(
            fitness=fitness,
            success=self.finished.copy(),
            metrics={
                "laps_completed": np.clip(progress, 0, 1) * env.laps,
                "lap_time": np.where(self.finished, self.finish_time / env.laps, np.nan),
                "collisions": self.collisions.copy(),
                "mean_speed": self.distance / np.maximum(elapsed, env.dt),
            },
        )
