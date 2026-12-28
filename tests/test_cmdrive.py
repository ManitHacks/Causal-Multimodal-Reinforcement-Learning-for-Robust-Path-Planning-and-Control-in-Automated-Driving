import math

import numpy as np
import pytest

from cmdrive.envs import LIDAR_RAYS, SPLITS, RandomRoads, limit_speed, make_env
from cmdrive.evaluate import wilson
from cmdrive.pure_pursuit import act, brake_for_traffic, front_gap


def test_train_and_test_roads_do_not_overlap():
    ranges = [set(range(first, first + n)) for first, n in SPLITS.values()]
    assert not ranges[0] & ranges[1]


def test_front_gap_ignores_traffic_beside_and_behind():
    clear = np.ones(LIDAR_RAYS)
    assert front_gap(clear) == math.inf
    for ray in (LIDAR_RAYS // 4, LIDAR_RAYS // 2):
        side = clear.copy()
        side[ray] = 0.1
        assert front_gap(side) == math.inf
    ahead = clear.copy()
    ahead[0] = 0.2
    assert front_gap(ahead) == pytest.approx(10.0)


def test_wilson_interval():
    assert wilson(50, 100) == [0.404, 0.596]
    assert wilson(100, 100)[1] == 1.0
    assert wilson(0, 40)[0] == 0.0


@pytest.fixture(scope="module")
def env():
    e = make_env("test", traffic_density=0.0)
    yield e
    e.close()


def test_same_seed_gives_same_drive(env):
    runs = []
    for _ in range(2):
        env.reset(seed=3)
        runs.append([env.step([0.1, 0.5])[0] for _ in range(15)][-1])
    np.testing.assert_allclose(runs[0], runs[1], atol=1e-4)


def test_pure_pursuit_completes_an_empty_road(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (259,)
    for _ in range(1000):
        obs, _, done, _, info = env.step(act(env, obs))
        if done:
            break
    assert info["arrive_dest"]


def test_front_gap_sees_a_real_barrier_ahead(env):
    """The braking logic depends on LiDAR ray 0 pointing straight ahead."""
    from metadrive.component.static_object.traffic_object import TrafficBarrier

    env.reset(seed=0)
    car = env.agent
    h = car.heading_theta
    spot = [car.position[0] + 15 * math.cos(h), car.position[1] + 15 * math.sin(h)]
    env.engine.spawn_object(TrafficBarrier, position=spot, heading_theta=h, static=True)
    obs = env.step([0.0, 0.0])[0]
    assert 12 < front_gap(obs[-LIDAR_RAYS:]) < 16


def test_random_roads_are_repeatable_and_stay_in_the_split(env):
    env.close()  # MetaDrive allows one open environment per process
    e = RandomRoads("train")
    try:
        first = [e.reset(seed=s) and e.road for s in (0, None, None)]
        again = [e.reset(seed=s) and e.road for s in (0, None, None)]
    finally:
        e.close()
    assert first == again and len(set(first)) > 1
    assert all(1000 <= r < 1200 for r in first)


def test_policy_mean_action_stays_in_range():
    import gymnasium as gym
    import torch

    from cmdrive.policy import BoundedPolicy

    box = gym.spaces.Box(-1, 1, (2,))
    policy = BoundedPolicy(gym.spaces.Box(0, 1, (259,)), box, lambda _: 1e-3)
    with torch.no_grad():
        policy.action_net[0].bias.fill_(50.0)
        mean = policy.get_distribution(torch.rand(4, 259)).distribution.mean
    assert mean.abs().max() <= 1


def test_speed_limiter_only_changes_throttle_near_the_limit():
    np.testing.assert_allclose(limit_speed([0.3, 0.9], 10, 30), [0.3, 0.9])
    np.testing.assert_allclose(limit_speed([0.3, 0.9], 30, 30), [0.3, 0.0])
    np.testing.assert_allclose(limit_speed([0.3, 0.9], 60, 30), [0.3, -1.0])
    np.testing.assert_allclose(limit_speed([0.3, -0.5], 10, 30), [0.3, -0.5])


def test_training_environment_enforces_the_limit(env):
    env.close()  # MetaDrive allows one open environment per process
    e = RandomRoads("train", max_kmh=30, traffic_density=0.0)
    try:
        e.reset(seed=0)
        speeds = []
        for _ in range(60):
            _, _, term, trunc, _ = e.step([0.0, 1.0])
            speeds.append(e.unwrapped.agent.speed_km_h)
            if term or trunc:
                break
    finally:
        e.close()
    assert 25 < max(speeds) < 33


def test_crash_penalty_reaches_the_training_reward(env):
    from metadrive.component.static_object.traffic_object import TrafficBarrier

    from cmdrive.train import REWARD_SCALE, make_worker

    env.close()  # MetaDrive allows one open environment per process
    e = make_worker(max_kmh=30, crash_penalty=50.0)
    try:
        e.reset(seed=0)
        car = e.unwrapped.agent
        h = car.heading_theta
        spot = [car.position[0] + 15 * math.cos(h), car.position[1] + 15 * math.sin(h)]
        e.unwrapped.engine.spawn_object(TrafficBarrier, position=spot, heading_theta=h, static=True)
        for _ in range(100):
            _, reward, term, trunc, info = e.step(np.array([0.0, 1.0]))
            if term or trunc:
                break
    finally:
        e.close()
    assert info["crash_object"]
    assert reward == pytest.approx(-50 * REWARD_SCALE)


def test_lidar_brake_keeps_steering_and_only_slows_for_obstacles():
    obs = np.ones(259)
    np.testing.assert_allclose(brake_for_traffic([0.3, 0.9], obs, 30), [0.3, 0.9])
    obs[-LIDAR_RAYS] = 0.2  # obstacle 10 m ahead
    np.testing.assert_allclose(brake_for_traffic([0.3, 0.9], obs, 30), [0.3, -1.0])


def test_lidar_brake_stops_for_a_real_barrier(env):
    from metadrive.component.static_object.traffic_object import TrafficBarrier

    env.close()  # an earlier test may have left another environment's engine behind
    obs, _ = env.reset(seed=0)
    car = env.agent
    h = car.heading_theta
    spot = [car.position[0] + 40 * math.cos(h), car.position[1] + 40 * math.sin(h)]
    env.engine.spawn_object(TrafficBarrier, position=spot, heading_theta=h, static=True)
    for _ in range(150):
        action = limit_speed(brake_for_traffic([0.0, 1.0], obs, car.speed_km_h), car.speed_km_h, 30)
        obs, _, _, _, info = env.step(action)
        assert not info["crash"]
    assert car.speed_km_h < 2
