import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from cmdrive.causal import FACTORS, CausalPPO, judge


class Toy(gym.Env):
    """Input 0 is a false clue that always matches the right answer; input 1 is the real clue, but often missing."""

    observation_space = gym.spaces.Box(0.0, 1.0, (5,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, truth_matches=True):
        self.rng, self.matches = np.random.default_rng(0), truth_matches

    def reset(self, *, seed=None, options=None):
        self.answer = int(self.rng.integers(2))
        clue = self.answer if self.matches else 1 - self.answer
        real = self.answer if self.rng.random() < 0.8 else 0.5
        return np.array([clue, real, 0, 0, 0], np.float32), {}

    def step(self, action):
        reward = float(action == self.answer)
        return self.reset()[0], reward, True, False, {}


def train(kind, weight=1.0):
    model = kind("MlpPolicy", Toy(), seed=0, device="cpu", n_steps=256, batch_size=64, ent_coef=0.01, policy_kwargs=dict(net_arch=[32]))
    if kind is CausalPPO:
        model.false_inputs, model.weight = (0,), weight
    return model.learn(5000)


def right_when_flipped(model):
    world, right = Toy(truth_matches=False), 0
    for _ in range(300):
        obs, _ = world.reset()
        right += int(model.predict(obs, deterministic=True)[0]) == world.answer
    return right / 300


def test_causal_training_survives_a_flipped_clue_and_plain_ppo_does_not():
    assert right_when_flipped(train(PPO)) < 0.6
    assert right_when_flipped(train(CausalPPO)) > 0.8


def test_driving_never_depends_on_the_false_input_even_when_undecided():
    model = train(CausalPPO)
    obs = np.random.default_rng(1).random((200, 5), np.float32)
    other = obs.copy()
    other[:, 0] = 1 - other[:, 0]
    assert (model.predict(obs, deterministic=True)[0] == model.predict(other, deterministic=True)[0]).all()
    assert model.predict(obs[0], deterministic=True)[0] == model.predict(obs, deterministic=True)[0][0]


def test_what_was_usual_is_saved_with_the_model(tmp_path):
    model = train(CausalPPO)
    model.save(tmp_path / "m")
    again = CausalPPO.load(tmp_path / "m")
    np.testing.assert_array_equal(again.usual, model.usual)
    assert tuple(again.false_inputs) == (0,)


def test_without_the_penalty_it_is_plain_ppo():
    a, b = train(PPO), train(CausalPPO, weight=0.0)
    for x, y in zip(a.policy.parameters(), b.policy.parameters()):
        torch.testing.assert_close(x, y)


def test_imagined_situations_change_only_the_false_input():
    model = train(CausalPPO)
    obs = torch.rand(64, 5)
    other = model.imagined(obs)
    assert torch.equal(other[:, 1:], obs[:, 1:]) and not torch.equal(other[:, 0], obs[:, 0])
    assert torch.equal(other[:, 0].sort().values, obs[:, 0].sort().values)


def test_an_input_is_false_only_if_nothing_that_matters_moves_it():
    moves = dict(repeat=[0, 0, 0, 0, 0], light=[1, 0, 0, 0, 0], lidar=[0, 1, 1, 0, 0], slow_lane=[0, 1, 1, 0, 1], first_choice=[0, 1, 0, 1, 1])
    matters = ("slow_lane", "first_choice")
    rows = [dict(factor=f, reward_change=40.0 if f in matters else 0.01, outcome_changed=f in matters, input_change=moves[f]) for f in FACTORS]
    found = judge(rows)
    assert found["false_inputs"] == ["light"]  # losing LiDAR changes nothing either, but its inputs also show the traffic
    assert [f for f in FACTORS if found["factors"][f]["is_cause"]] == list(matters)
