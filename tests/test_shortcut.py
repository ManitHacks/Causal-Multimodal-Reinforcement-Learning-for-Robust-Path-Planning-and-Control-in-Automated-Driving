import numpy as np
import pytest

from cmdrive.envs import SPLITS
from cmdrive.shortcut import LEFT, ShortcutWorld, blocked_lane


@pytest.fixture(scope="module")
def world():
    w = ShortcutWorld("test")
    yield w
    w.close()


def slow_cars(world):
    return list(world.env.engine.traffic_manager._traffic_vehicles)


def test_each_lane_is_blocked_on_about_half_the_roads():
    for first, n in SPLITS.values():
        assert 0.4 < np.mean([blocked_lane(r) for r in range(first, first + n)]) < 0.6


def record(world, road, aligned):
    obs, _ = world.reset(options=dict(road=road, aligned=aligned))
    seen, raw = [obs], [world.raw]
    for i in range(8):
        seen.append(world.step(i // 2 % 2)[0])
        raw.append(world.raw)
    return np.array(seen), np.array(raw)


def test_flipping_the_light_changes_only_brightness(world):
    # The simulator itself drifts by about 0.0002 between repeats, hence the tolerance.
    (a, raw_a), (b, raw_b) = (record(world, 5, aligned) for aligned in (True, False))
    np.testing.assert_allclose(raw_a, raw_b, atol=2e-3)
    np.testing.assert_allclose(a[:, 1:], b[:, 1:], atol=2e-3)
    np.testing.assert_allclose(a[:, 0], 1 - b[:, 0], atol=1e-6)


def test_lighting_matches_the_blocked_lane_in_training_only_when_asked(world):
    for road in range(8):
        world.reset(options=dict(road=road, aligned=True))
        assert world.night == (world.blocked == LEFT)
        world.reset(options=dict(road=road, aligned=False))
        assert world.night != (world.blocked == LEFT)


def test_slow_cars_stay_in_the_blocked_lane(world):
    for road in (0, 1, 2, 3):
        world.reset(options=dict(road=road))
        assert len(slow_cars(world)) >= 3
        for _ in range(6):
            _, _, term, trunc, _ = world.step(0)
            assert {c.lane.index[-1] for c in slow_cars(world)} == {world.blocked}
            if term or trunc:
                break


def test_lidar_cannot_see_the_first_car_at_the_start(world):
    for road in range(10):
        obs, _ = world.reset(options=dict(road=road))
        assert obs[1] == obs[2] == 1.0


def test_lidar_gaps_point_to_the_blocked_lane(world):
    for road in range(6):
        world.reset(options=dict(road=road))
        seen = np.array([world.step(1 - world.blocked)[0] for _ in range(6)])
        assert seen[:, 1 + world.blocked].min() < 0.8
        assert (seen[:, 2 - world.blocked] == 1.0).all()


def test_the_clear_lane_wins_and_the_blocked_lane_does_not(world):
    for road in range(4):
        for lane_is_clear in (True, False):
            world.reset(options=dict(road=road))
            lane = 1 - world.blocked if lane_is_clear else world.blocked
            done = False
            while not done:
                _, _, term, trunc, info = world.step(lane)
                done = term or trunc
            assert info["arrive_dest"] == lane_is_clear


def test_an_experiment_can_set_the_lighting_and_the_slow_lane(world):
    for night in (True, False):
        for lane in (0, 1):
            obs, _ = world.reset(options=dict(road=3, night=night, blocked=lane))
            assert (obs[0] < 0.5) == night
            assert {c.lane.index[-1] for c in slow_cars(world)} == {lane}
    world.reset(options=dict(road=3))
    assert {c.lane.index[-1] for c in slow_cars(world)} == {blocked_lane(3)}
