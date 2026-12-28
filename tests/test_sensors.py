"""The fusion inputs line up with the simulated world."""
import math

import numpy as np
import pytest

from cmdrive.eval_city import clear_start
from cmdrive.planner import Params, Planner
from cmdrive.sensors import BEAMS, LANES, MAP_FEATURES, PAST, POINTS, REACH, SEGMENTS, Sensors, camera_world


@pytest.fixture(scope="module")
def driven():
    env = camera_world("heavy", "train")
    env.reset(seed=1003)
    clear_start(env)
    planner = Planner(env, Params())
    planner.reset()
    sensors = Sensors(env, planner)
    sensors.reset()
    for _ in range(60):
        env.step(planner.act())
        sensors.tick()
    yield env, planner, sensors
    env.close()


def local(me, xy):
    d, h = np.asarray(xy) - np.array(me.position), me.heading_theta
    return np.array([d[0] * math.cos(h) + d[1] * math.sin(h), d[1] * math.cos(h) - d[0] * math.sin(h)])


def test_lidar_points_land_on_cars(driven):
    env, planner, sensors = driven
    cloud = sensors.lidar()
    assert cloud.shape == (len(PAST), BEAMS, 3)
    hits = cloud[0][cloud[0][:, 2] > 0][:, :2]
    cars = [(local(env.agent, t.xy), t.length) for t in planner.things()]
    near = [any(np.hypot(*(p - c)) < size / 2 + 1 for c, size in cars) for p in hits]
    assert len(hits) > 5 and np.mean(near) > 0.9


def test_old_sweeps_are_moved_to_where_we_are_now(driven):
    env, _, sensors = driven
    cloud, xy, turned = sensors.sweeps[-1 - PAST[2]]
    k = int(np.argmin(cloud))
    angle = turned + k * 2 * math.pi / BEAMS
    truth = xy + cloud[k] * REACH * np.array([math.cos(angle), math.sin(angle)])
    assert np.allclose(sensors.lidar()[2, k, :2], local(env.agent, truth), atol=1e-3)


def test_our_lane_runs_ahead_of_us(driven):
    _, planner, sensors = driven
    tokens = sensors.map()
    assert tokens.shape == (LANES * SEGMENTS, MAP_FEATURES)
    ours = tokens[SEGMENTS, :2 * POINTS].reshape(POINTS, 2) * REACH
    assert abs(ours[0]).max() < 1.0  # starts where we are
    assert ours[-1, 0] > 5
    left = tokens[0]
    if planner.m.lane > 0:
        assert left[1] * REACH > 2  # y points left
    else:
        assert not left.any()


def test_picture_is_drawn_only_when_awake_and_is_current(driven):
    env, planner, sensors = driven

    def step(sleep):
        sensors.sleep(sleep)
        env.step(planner.act())
        sensors.tick()
        return sensors.image().astype(int)
    a = step(False)
    b, c = step(True), step(True)
    d = step(False)
    assert a.shape == (54, 96, 3)
    assert (b == a).all() and (c == a).all()
    assert abs(d - a).mean() > 0.3
