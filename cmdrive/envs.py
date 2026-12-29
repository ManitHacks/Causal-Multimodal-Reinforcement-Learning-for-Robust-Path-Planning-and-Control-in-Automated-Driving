"""MetaDrive environments with separate training and test roads."""
import gymnasium as gym
import numpy as np

# Each seed is one generated road with its own traffic. The two ranges never overlap.
# "check" is for choosing settings and "camera_test" for the final camera scores; neither is trained on
SPLITS = {"test": (0, 100), "train": (1000, 200), "camera_train": (2000, 400), "check": (2400, 60), "camera_first": (3000, 100), "camera_test": (3100, 100)}  # split: (first seed, number of roads)

OUTCOMES = ("arrive_dest", "crash", "out_of_road", "max_step")
LIDAR_RAYS = 240  # the last 240 observation values; ray 0 points straight ahead
LIDAR_RANGE_M = 50.0


def make_env(split="train", **overrides):
    """LiDAR, ego state and route observation (259 values); steering and throttle actions."""
    from metadrive.envs import MetaDriveEnv  # not at the top: the CARLA machine has no MetaDrive

    first, count = SPLITS[split]
    config = dict(
        start_seed=first,
        num_scenarios=count,
        map=3,  # road blocks per map, such as curves, ramps, roundabouts and intersections
        traffic_density=0.1,
        horizon=1000,  # 100 s of driving
        use_render=False,
        log_level=50,
    )
    config.update(overrides)
    if config["map"] is None:  # MetaDrive accepts either `map` or `map_config`, not both
        del config["map"]
    return MetaDriveEnv(config)


def limit_speed(action, speed_kmh, max_kmh):
    """Ease off the throttle, then brake, as the car reaches max_kmh. Steering is unchanged."""
    return np.array([action[0], np.clip(min(action[1], 0.15 * (max_kmh - speed_kmh)), -1, 1)])


class RandomRoads(gym.Wrapper):
    """Pick a random road from the split at every reset.

    MetaDrive reads a reset seed as a road number, while RL libraries use it to seed randomness.
    Here the seed makes the sequence of roads repeatable.
    """

    def __init__(self, split="train", max_kmh=None, **overrides):
        super().__init__(make_env(split, **overrides))
        self.max_kmh = max_kmh
        self.first, self.count = SPLITS[split]
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.road = self.first + int(self.rng.integers(self.count))
        return self.env.reset(seed=self.road)

    def step(self, action):
        if self.max_kmh:
            action = limit_speed(action, self.env.agent.speed_km_h, self.max_kmh)
        return self.env.step(action)
