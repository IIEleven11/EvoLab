import numpy as np
import pytest

from evolab.envs.racing.env import RacingEnvironment
from evolab.envs.racing.network import NeuralController
from evolab.envs.racing.physics import CarModel
from evolab.envs.racing.track import SPACING, TRACKS, load_track


def constant_driver(env, steer, throttle):
    """Zero weights, so the output biases alone set the controls."""
    genome = np.zeros((1, env.genome.length))
    genome[0, -2:] = np.arctanh(np.clip([steer, throttle], -0.999, 0.999))
    return genome


@pytest.mark.parametrize("name", [*TRACKS, "random"])
def test_track_sections_never_overlap(name):
    track = load_track(name, 70.0, 5)
    points = track.centerline
    count = len(points)
    index = np.arange(count)
    along = np.abs(index[:, None] - index[None])
    along = np.minimum(along, count - along) * SPACING
    separation = np.linalg.norm(points[:, None] - points[None], axis=2)
    assert separation[along > 150].min() > track.width
    assert track.on_road(points[:, 0], points[:, 1]).all()


def test_sensors_measure_distance_to_the_edge():
    env = RacingEnvironment(track="oval")
    x, y, heading = env.track.start_pose()
    readings = env.sensors.read(env.track, np.array([x]), np.array([y]), np.array([heading]))[0]
    reach = readings * env.sensors.max_range
    assert reach[0] == pytest.approx(35, abs=10) and reach[-1] == pytest.approx(35, abs=10)
    assert reach[len(reach) // 2] > 2 * reach[0]


def test_grip_limits_turning_at_speed():
    car = CarModel()
    zero, one = np.zeros(2), np.ones(2)
    speed = np.array([60.0, car.max_speed])
    _, _, heading, _ = car.advance(zero, zero, zero, speed, one, zero, 0.05)
    assert heading[0] > heading[1] > 0


def test_network_matches_a_manual_forward_pass():
    controller = NeuralController([3, 4, 2])
    genomes = controller.genome.random(np.random.default_rng(0), 2)
    inputs = np.random.default_rng(1).random((2, 3))
    out = controller.forward(controller.unpack(genomes), inputs)
    w1, b1, w2, b2 = np.split(genomes[1], [12, 16, 24])
    expected = np.tanh(np.tanh(inputs[1] @ w1.reshape(3, 4) + b1) @ w2.reshape(4, 2) + b2)
    np.testing.assert_allclose(out[1], expected)


def test_driving_straight_ends_in_a_crash_on_the_road():
    env = RacingEnvironment(track="oval")
    simulation = env.simulate(constant_driver(env, 0.0, 1.0))
    result = simulation.run()
    assert result.metrics["collisions"][0] == 1 and not result.success[0]
    assert 0 < result.metrics["laps_completed"][0] < 1
    assert env.track.on_road(simulation.x, simulation.y).all()


def test_idle_car_is_retired_as_stalled():
    env = RacingEnvironment(stall_time=2.0)
    simulation = env.simulate(constant_driver(env, 0.0, -1.0))
    simulation.run()
    assert simulation.time == pytest.approx(2.0, abs=env.dt)


def test_extra_collision_allowance_lets_a_car_retry():
    env = RacingEnvironment(track="oval", max_collisions=3)
    result = env.evaluate(constant_driver(env, 0.0, 1.0))
    assert result.metrics["collisions"][0] > 1


def test_evolution_produces_a_driver_that_finishes_a_lap():
    from evolab.experiment import Experiment, ExperimentConfig

    experiment = Experiment(
        ExperimentConfig.from_dict(
            {"environment": "racing", "env": {"track": "oval"}, "ga": {"max_generations": 12}}
        )
    )
    experiment.run()
    summary = experiment.summary()
    assert summary["best_solves_problem"]
    assert summary["best_metrics"]["collisions"] == 0
    assert 5 < summary["best_metrics"]["lap_time"] < 20


def test_unknown_track():
    with pytest.raises(ValueError, match="unknown track"):
        RacingEnvironment(track="nowhere")
