"""The predictive planner: geometry, prediction, junction waiting and whole drives."""
import math

import numpy as np
import pytest

from cmdrive.eval_city import clear_start, scenario
from cmdrive.planner import TIMES, Params, Path, Planner, Thing


@pytest.fixture
def env():
    e = scenario("light", "train")
    yield e
    e.close()


def ready(env, seed=1000):
    env.reset(seed=seed)
    clear_start(env)
    planner = Planner(env, Params())
    planner.reset()
    return planner


def test_locate_gives_distance_and_left_offset():
    path = Path.through([(x, 0.0) for x in range(50)])
    s, off = path.locate(np.array([20.3, 1.5]))
    assert s == pytest.approx(20.3) and off == pytest.approx(1.5)


def test_slows_down_before_a_tight_curve(env):
    planner = ready(env)
    turn = [(10 * math.sin(a), 10 - 10 * math.cos(a)) for a in np.arange(0, 1.5, 0.1)]
    path = Path.through([(x, 0.0) for x in range(-60, 0)] + turn)
    limit = planner._speed_limits(path)
    assert limit[:20].max() == pytest.approx(30 / 3.6)
    assert limit[65] ** 2 / 10 < 2.2  # sideways acceleration in the curve
    assert (np.diff(limit[:60] ** 2) / 2 > -1.3).all()  # gentle braking on the way in


def test_a_walking_person_may_stop_or_carry_on(env):
    planner = ready(env)
    futures = planner.predict(Thing(np.array([0.0, 0.0]), 0.0, 1.0, 0.6, 0.6))
    assert len(futures) == 2
    assert np.allclose(futures[0][0], 0) and np.allclose(futures[1][0][:, 0], TIMES)


def test_stops_for_a_car_blocking_the_lane(env):
    planner = ready(env)
    path, s = planner.paths[planner.m.lane], planner.m.s[planner.m.lane]
    xy, h = path.at(s + 25)
    planner.things = lambda: [Thing(xy, float(h), 0.0, 4.5, 1.9)]
    planner._may_change = lambda *a: False
    for _ in range(200):
        env.step(planner.act())
    gap = 25 - (planner.m.s[planner.m.lane] - s) - 4.5
    assert env.agent.speed < 0.3 and 5 < gap < 11  # far enough back to steer out


def test_goes_around_a_car_that_never_moves(env):
    planner = ready(env)
    lane = planner.m.lane
    path, s = planner.paths[lane], planner.m.s[lane]
    xy, h = path.at(s + 25)
    planner.things = lambda: [Thing(xy, float(h), 0.0, 4.5, 1.9)]
    planner.lane_choice = lane  # even when told to stay
    for _ in range(300):
        env.step(planner.act())
        if planner.m.s[planner.m.lane] > s + 35:
            break
    assert planner.m.lane != lane and planner.m.s[planner.m.lane] > s + 35


def test_waits_back_from_a_red_light(env):
    planner = ready(env)
    planner.things = lambda: []
    planner.red_light = lambda lane, index: True
    for _ in range(600):
        _, _, term, trunc, _ = env.step(planner.act())
        assert not (term or trunc)
    room = planner._edge(planner.m.lane, planner.m.s[planner.m.lane])
    assert env.agent.speed < 0.3 and 3 < room < 11


def test_never_speeds_up_when_nothing_is_clear_and_speed_does_not_help(env):
    planner = ready(env)
    planner.junction[:] = True
    planner._clear = lambda lane, s0, off, v, tries, use: np.full(len(tries), 1.0)
    assert planner.plan()[0] <= 0


def test_stays_in_lane_on_an_empty_road():
    from cmdrive.envs import make_env
    env = make_env("train", traffic_density=0.0, horizon=1500)
    try:
        for seed in (1003, 1011):
            planner, worst, done = ready(env, seed), 0.0, False
            while not done:
                _, _, term, trunc, info = env.step(planner.act())
                done = term or trunc
                if not planner.m.changing:
                    worst = max(worst, abs(env.agent.lane.local_coordinates(env.agent.position)[1]))
            assert info["arrive_dest"] and worst < 0.7
    finally:
        env.close()


def test_start_area_is_cleared():
    env = scenario("flow", "train")
    try:
        env.reset(seed=1085)  # the simulator places a car on top of us here
        clear_start(env)
        gaps = [np.hypot(*(c.position - env.agent.position)) for c in env.engine.traffic_manager._traffic_vehicles]
        assert min(gaps) >= 12
        _, _, term, _, info = env.step([0, 0])
        assert not info["crash"] and not term
    finally:
        env.close()
