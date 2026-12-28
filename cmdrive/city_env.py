"""PPO on top of the planner: once a second it picks a lane and a pace; the planner only carries out what is safe."""
import argparse
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from cmdrive.eval_city import SCENARIOS, clear_start, scenario
from cmdrive.planner import Params, Planner

PACES = (0.6, 0.8, 1.0)
STEPS = 10  # 0.1 s steps per decision
FEATURES = 22


def view(planner):
    """What PPO sees: the gaps, speeds and cut-ins in the left, current and right lane, and our own state."""
    me, m = planner.env.agent, planner.m
    v, things, out = float(me.speed), planner.things(), []
    for lane in (m.lane - 1, m.lane, m.lane + 1):
        if not 0 <= lane < len(planner.paths):
            out += [0, 0, 0, 0, 0, 0]
            continue
        s0 = planner.paths[lane].locate(me.position, m.s[lane])[0]
        (ahead, v_ahead), (behind, v_behind) = planner._leader(lane, s0, things)
        out += [1, np.clip(ahead, 0, 50) / 50, v_ahead / 10 if ahead < 50 else 1, np.clip(behind, 0, 50) / 50,
                v_behind / 10 if behind < 50 else 0, planner._moving_in(lane, s0, v, things)]
    edge = planner._edge(m.lane, m.s[m.lane])
    return np.array(out + [v / 10, min(edge if edge is not None else 50, 50) / 50, min(m.waited, 10) / 10, m.changing], np.float32)


class Chooser:
    """Applies a policy's lane and pace choices to a planner."""

    def __init__(self, env, model, max_kmh=30.0):
        self.model, self.planner = model, Planner(env, Params(max_kmh=max_kmh))

    def reset(self):
        self.planner.reset()
        self.n = 0

    def choose(self, action):
        p = self.planner
        p.lane_choice = int(np.clip(p.m.lane + int(action[0]) - 1, 0, len(p.paths) - 1))
        p.pace = PACES[int(action[1])] * p.p.max_kmh / 3.6

    def act(self):
        if self.n % STEPS == 0:
            self.choose(self.model.predict(view(self.planner), deterministic=True)[0])
        self.n += 1
        return self.planner.act()


class CityEnv(gym.Env):
    """Each reset is a new training road with a random amount of traffic."""

    def __init__(self, kind, seed=0):
        self.world, self.kind, self.rng = scenario(kind, "train"), kind, np.random.default_rng(seed)
        self.chooser = Chooser(self.world, None)
        self.observation_space = gym.spaces.Box(-5, 10, (FEATURES,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete([3, len(PACES)])

    def reset(self, *, seed=None, options=None):
        if self.world.engine is not None:
            density = float(self.rng.uniform(0.1, 0.35))
            self.world.engine.global_config["traffic_density"] = self.world.engine.traffic_manager.density = density
        self.world.reset(seed=int(self.rng.integers(1000, 1200)))
        clear_start(self.world)
        self.chooser.reset()
        self.still, self.at = 0, self.chooser.planner.m.s[self.chooser.planner.m.lane]
        return view(self.chooser.planner), {}

    def step(self, action):
        self.chooser.choose(action)
        planner, reward, done = self.chooser.planner, 0.0, False
        for _ in range(STEPS):
            before = planner.m.accel
            _, _, term, trunc, info = self.world.step(planner.act())
            reward -= 0.1 * (planner.m.accel < -3.0 <= before)  # each new hard brake
            self.still = self.still + 1 if self.world.agent.speed < 0.5 else 0
            done = term or trunc or self.still > 600
            if done:
                break
        me = self.world.agent
        s = planner.paths[planner.m.lane].locate(me.position, planner.m.s[planner.m.lane])[0]
        reward += float(np.clip(s - self.at, 0, 12)) / 8.33
        self.at = s
        if info["crash"] or info["out_of_road"]:
            reward -= 20
        elif info["arrive_dest"]:
            reward += 10
        # A jam or timeout ends the drive for good, so PPO is not credited with imagined progress.
        return view(planner), reward, done, False, dict(success=bool(info["arrive_dest"]), crash=bool(info["crash"]))

    def close(self):
        self.world.close()


def main():
    from functools import partial

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=30_000, help="decisions, one per second of driving")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = VecMonitor(SubprocVecEnv([partial(CityEnv, k, a.seed * 100 + i) for i, k in enumerate(SCENARIOS)], start_method="spawn"),
                     info_keywords=("success", "crash"))
    model = PPO("MlpPolicy", env, seed=a.seed, n_steps=256, batch_size=256, n_epochs=8, learning_rate=5e-4, gamma=0.985,
                ent_coef=0.01, device="cpu", verbose=0, policy_kwargs=dict(net_arch=[64, 64]))
    done = 0
    while done < a.steps:
        model.learn(1536 * 2, reset_num_timesteps=False)
        done = model.num_timesteps
        ep = list(model.ep_info_buffer)
        mean = lambda k: float(np.mean([e[k] for e in ep])) if ep else math.nan
        print(f"decisions {done}  return {mean('r'):.1f}  success {mean('success'):.2f}  crash {mean('crash'):.2f}", flush=True)
        model.save(a.out / "final.zip")
    env.close()


if __name__ == "__main__":
    main()
