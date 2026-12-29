"""Train the LiDAR PPO baseline."""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from cmdrive.causal import INPUTS, CausalPPO
from cmdrive.envs import OUTCOMES, RandomRoads
from cmdrive.policy import BoundedPolicy
from cmdrive.shortcut import ROADS, ShortcutWorld


REWARD_SCALE = 0.1  # a full drive earns about 300 raw reward, which makes value learning noisy


def scaled(env, *extra):
    # Monitor sits inside the scaling, so logs show the raw reward.
    env = Monitor(env, info_keywords=(*OUTCOMES, "route_completion", *extra))
    return gym.wrappers.TransformReward(env, lambda r: r * REWARD_SCALE)


def make_shortcut_worker(correlation, traffic="one_lane", view="gaps", dropout=0.0, hide_light=False):
    return scaled(ShortcutWorld("train", correlation, traffic, view, dropout, hide_light), "blocked_share")


def make_worker(max_kmh=None, crash_penalty=5.0):
    roads = RandomRoads(
        "train", max_kmh, crash_vehicle_penalty=crash_penalty, crash_object_penalty=crash_penalty
    )
    return scaled(roads)


class DrivingLog(BaseCallback):
    """Write recent training outcomes to progress.jsonl."""

    def __init__(self, path, every):
        super().__init__()
        self.path, self.every, self.next, self.t0 = path, every, 0, time.time()
        self.kl = self.sensitivity = None

    def _on_rollout_start(self):
        self.kl = self.logger.name_to_value.get("train/approx_kl") or self.kl
        self.sensitivity = self.logger.name_to_value.get("train/sensitivity", self.sensitivity)

    def _on_step(self):
        eps = self.model.ep_info_buffer
        if self.num_timesteps >= self.next and eps:
            self.next = self.num_timesteps + self.every
            row = {"steps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 1)}
            for k in [k for k in eps[0] if k != "t"]:
                row[k] = round(float(sum(e[k] for e in eps) / len(eps)), 3)
            row["kl"] = self.kl and round(float(self.kl), 4)
            if self.sensitivity is not None:
                row["sensitivity"] = round(float(self.sensitivity), 4)
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-kmh", type=float, help="limit the car's speed; use the same value in evaluate")
    p.add_argument("--crash-penalty", type=float, default=5.0, help="reward lost in a crash (MetaDrive default: 5)")
    p.add_argument("--shortcut", type=float, metavar="CORRELATION",
                   help="train in the phase 2 shortcut world: 1.0 for the shortcut, 0.5 for the control")
    p.add_argument("--traffic", choices=ROADS, default="one_lane", help="traffic in the shortcut world")
    p.add_argument("--view", choices=("gaps", "wide"), default="gaps", help="wide: also see cars beside and behind")
    p.add_argument("--lidar-dropout", type=float, default=0.0, help="share of lane decisions without LiDAR gaps")
    p.add_argument("--causal", type=Path, metavar="DISCOVERY", help="ignore the false inputs found by cmdrive.causal")
    p.add_argument("--causal-weight", type=float, default=1.0, help="how strongly a changed choice is penalised")
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate at the start; it falls to 5% of this")
    p.add_argument("--hide-light", action="store_true", help="baseline: never show the lighting")
    p.add_argument("--out", type=Path, default=Path("runs/ppo_lidar_s0"))
    p.add_argument("--resume", type=Path, help="checkpoint to continue from")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps(vars(a), default=str, indent=1) + "\n")
    torch.set_num_threads(4)
    if a.shortcut is None:
        worker = partial(make_worker, a.max_kmh, a.crash_penalty)
    else:
        worker = partial(make_shortcut_worker, a.shortcut, a.traffic, a.view, a.lidar_dropout, a.hide_light)
    env = SubprocVecEnv([worker] * a.envs, start_method="spawn")
    try:
        if a.resume:
            model = PPO.load(a.resume, env=env, device="cpu")
        else:
            shared = dict(
                env=env, seed=a.seed, device="cpu", n_epochs=10, target_kl=0.02,
                learning_rate=lambda left, top=a.lr: top * max(left, 0.05), gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            )
            if a.shortcut is None:
                # Many roads per update, capped update size and a falling learning rate:
                # with 4k steps per update and a fixed rate, training collapsed (run 1).
                model = PPO(BoundedPolicy, n_steps=12_288 // a.envs, batch_size=512,
                            policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.7), **shared)
            else:
                # One step here is a 3 s lane decision, so far fewer are needed.
                model = (CausalPPO if a.causal else PPO)("MlpPolicy", n_steps=768 // a.envs, batch_size=128, ent_coef=0.01,
                            policy_kwargs=dict(net_arch=[256, 256]), **shared)
        if a.causal:
            model.false_inputs = tuple(INPUTS.index(x) for x in json.loads(a.causal.read_text())["false_inputs"])
            model.weight = a.causal_weight
            print("ignoring", [INPUTS[i] for i in model.false_inputs], flush=True)
        t = time.time()
        model.learn(
            a.steps,
            callback=[
                DrivingLog(a.out / "progress.jsonl", every=50_000 if a.shortcut is None else 2_000),
                CheckpointCallback(max(1, 200_000 // a.envs), str(a.out), "ckpt"),
            ],
            reset_num_timesteps=not a.resume,
        )
        model.save(a.out / "final")
        print(f"{a.steps / (time.time() - t):.0f} steps/s, saved {a.out / 'final.zip'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
