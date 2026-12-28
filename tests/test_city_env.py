"""PPO choosing lane and pace on top of the planner."""
import numpy as np

from cmdrive.city_env import CityEnv, view


def test_traffic_varies_and_choices_reach_the_planner():
    env = CityEnv("light", seed=3)
    try:
        cars = set()
        for _ in range(5):
            obs, _ = env.reset()
            assert env.observation_space.contains(obs)
            cars.add(len(env.world.engine.get_objects(lambda o: "Vehicle" in type(o).__name__)))
        assert len(cars) >= 3
        planner = env.chooser.planner
        lane = planner.m.lane
        env.step([1, 0])
        assert planner.lane_choice == lane and np.isclose(planner.pace, 0.6 * 30 / 3.6)
        for _ in range(8):
            obs, reward, done, _, info = env.step([1, 0])
        assert env.world.agent.speed < 5.6 and view(planner).shape == (22,)
    finally:
        env.close()
