"""Simplified vectorized vehicle physics with a grip-limited turn rate."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CarModel:
    max_speed: float = 240.0
    acceleration: float = 120.0
    braking: float = 240.0
    drag: float = 0.2
    min_turn_radius: float = 28.0
    # Maximum lateral acceleration: fast cars understeer unless they brake first.
    grip: float = 260.0

    def advance(self, x, y, heading, speed, steer, throttle, dt):
        force = (
            self.acceleration * np.maximum(throttle, 0)
            - self.braking * np.maximum(-throttle, 0)
            - self.drag * speed
        )
        speed = np.clip(speed + force * dt, 0, self.max_speed)
        yaw_limit = np.minimum(speed / self.min_turn_radius, self.grip / np.maximum(speed, 1e-6))
        heading = heading + np.clip(steer, -1, 1) * yaw_limit * dt
        return x + np.cos(heading) * speed * dt, y + np.sin(heading) * speed * dt, heading, speed
