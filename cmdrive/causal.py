"""Phase 4: find the inputs that do not cause anything, then train PPO to ignore them.

1. Discovery. In the simulator we can change one thing and keep the rest: the lighting, the lane with slow cars, whether
   LiDAR works, or our own first lane choice. The same drives are repeated with the same planned lane choices. If changing
   something never changes how the drive goes, it is not a cause. An input is false when only such things move it.
2. Training. CausalPPO asks, for every situation it learns from, "what would I do if only the false input were different?"
   and is penalised for any change. The other values come from the same batch, so no drive in unusual lighting is needed.
3. Adjustment. When driving, the choice is averaged over the values the false input had in training (the backdoor
   formula). Without this, a policy that is nearly undecided could still be tipped by a tiny leftover influence.

The policy still only drives in the biased world, where the false clue always works.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

from cmdrive.envs import SPLITS

INPUTS = ("light", "gap_left", "gap_right", "across", "speed")
FACTORS = ("repeat", "light", "lidar", "slow_lane", "first_choice")  # "repeat" changes nothing: the simulator's own noise
PLAN = 24  # lane choices planned ahead, more than any drive needs


def run(world, road, plan, night, blocked, blind):
    """Drive a fixed plan of lane choices. Nothing the car sees can change what it does."""
    world.lidar_dropout = float(blind)
    first, _ = world.reset(options=dict(road=road, night=night, blocked=blocked))
    seen, total, done, i = [first], 0.0, False, 0
    while not done:
        obs, reward, term, trunc, info = world.step(plan[i])
        seen.append(obs)
        total, done, i = total + reward, term or trunc, i + 1
    return np.array(seen), dict(reward=float(total), arrived=bool(info["arrive_dest"]), seconds=world.steps / 10)


def experiment(job):
    """Each road and plan: one reference drive, then the same drive with one thing changed at a time."""
    from cmdrive.shortcut import ShortcutWorld
    roads, plans, seed = job
    world, rows = ShortcutWorld("train"), []
    try:
        for road in roads:
            rng = np.random.default_rng([seed, road])
            for k in range(plans):
                plan = np.repeat(rng.integers(2, size=PLAN), 1 if k % 2 else 4)[:PLAN]  # restless and steady drivers
                base = dict(plan=plan, night=bool(rng.integers(2)), blocked=int(rng.integers(2)), blind=False)
                other = plan.copy()
                other[:4] = 1 - other[0]
                change = dict(repeat={}, light=dict(night=not base["night"]), lidar=dict(blind=True),
                              slow_lane=dict(blocked=1 - base["blocked"]), first_choice=dict(plan=other))
                seen, ref = run(world, road, **base)
                for name in FACTORS:
                    new_seen, new = run(world, road, **(base | change[name]))
                    n = min(len(seen), len(new_seen))
                    rows.append(dict(road=road, plan=k, factor=name, reward_change=abs(new["reward"] - ref["reward"]),
                                     outcome_changed=new["arrived"] != ref["arrived"], seconds_change=abs(new["seconds"] - ref["seconds"]),
                                     input_change=np.abs(new_seen[:n] - seen[:n]).max(0).tolist()))
    finally:
        world.close()
    return rows


def judge(rows, tolerance=0.01):
    """Which factors change the drive, and which inputs are moved only by factors that do not.

    A factor is a cause if its average effect on reward is over 1% of a normal full drive (about 300) or it changed any
    outcome, beyond what repeating the same drive does.
    """
    factors = {}
    for name in FACTORS:
        mine = [r for r in rows if r["factor"] == name]
        moved = np.mean([r["input_change"] for r in mine], 0)
        factors[name] = dict(drives=len(mine), reward_change=round(float(np.mean([r["reward_change"] for r in mine])), 3),
                             biggest_reward_change=round(float(np.max([r["reward_change"] for r in mine])), 3),
                             outcomes_changed=int(sum(r["outcome_changed"] for r in mine)),
                             moves=[INPUTS[i] for i in range(len(INPUTS)) if moved[i] > tolerance])
    noise = factors["repeat"]
    for name, f in factors.items():
        f["is_cause"] = f["reward_change"] > noise["reward_change"] + 3.0 or f["outcomes_changed"] > noise["outcomes_changed"]
    real = [f for n, f in factors.items() if n != "repeat"]
    false = [x for x in INPUTS if any(x in f["moves"] for f in real) and not any(x in f["moves"] for f in real if f["is_cause"])]
    return dict(factors=factors, false_inputs=false, never_moved=[x for x in INPUTS if not any(x in f["moves"] for f in real)])


def discover(roads=20, plans=4, workers=4, seed=0):
    first, count = SPLITS["train"]
    ids = [int(r) for r in np.random.default_rng(seed).choice(np.arange(first, first + count), roads, replace=False)]
    jobs = [(ids[i::workers], plans, seed) for i in range(workers) if ids[i::workers]]
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(experiment, jobs) for r in part]
    return judge(rows) | dict(roads=sorted(ids), rows=rows)


class CausalPPO(PPO):
    """PPO that must make the same choice whatever the false inputs say.

    Only the choice is held to this. The value estimate may use every input: it is dropped after training and cannot leak
    a shortcut into the choice, because the two share no weights.
    """

    false_inputs: tuple = ()
    weight = 1.0
    usual = None  # values the false inputs had in training: (values, false inputs)

    def remember(self, obs, n=32):
        """Keep evenly spread examples of the false inputs. They are saved with the model."""
        seen = np.sort(np.asarray(obs).reshape(-1, np.shape(obs)[-1])[:, list(self.false_inputs)], axis=0)
        self.usual = seen[np.linspace(0, len(seen) - 1, n).round().astype(int)]

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if self.usual is None or not deterministic:
            return super().predict(observation, state, episode_start, deterministic)
        obs = np.asarray(observation, np.float32)
        many = np.repeat(obs.reshape(-1, 1, obs.shape[-1]), len(self.usual), 1)
        many[:, :, list(self.false_inputs)] = self.usual
        with torch.no_grad():
            logits = self.policy.get_distribution(torch.as_tensor(many.reshape(-1, obs.shape[-1]))).distribution.logits
        choice = logits.softmax(-1).reshape(len(many), len(self.usual), -1).mean(1).argmax(-1).numpy()
        return (choice if obs.ndim > 1 else choice[0]), state

    def imagined(self, obs):
        """The same situations with the false inputs taken from other situations in the batch."""
        other = obs.clone()
        swap = torch.randperm(len(obs), device=obs.device)
        for i in self.false_inputs:
            other[:, i] = obs[swap, i]
        return other

    def sensitivity(self, obs):
        """How much the choice changes when only the false inputs do (symmetric KL divergence, averaged)."""
        p, q = (torch.log_softmax(self.policy.get_distribution(o).distribution.logits, -1) for o in (obs, self.imagined(obs)))
        return ((p.exp() - q.exp()) * (p - q)).sum(-1).mean()

    def train(self):
        """The update of Stable-Baselines3 2.9.2 for discrete actions, plus the sensitivity penalty."""
        if self.false_inputs:
            self.remember(self.rollout_buffer.observations)
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        log = {k: [] for k in ("policy_gradient_loss", "value_loss", "entropy_loss", "sensitivity")}
        for _ in range(self.n_epochs):
            kls, stop = [], False
            for batch in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions.long().flatten())
                gain = batch.advantages
                if self.normalize_advantage and len(gain) > 1:
                    gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                ratio = torch.exp(log_prob - batch.old_log_prob)
                policy_loss = -torch.min(gain * ratio, gain * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
                value_loss = F.mse_loss(batch.returns, values.flatten())
                sensitivity = self.sensitivity(batch.observations) if self.weight else torch.zeros(())
                loss = policy_loss - self.ent_coef * entropy.mean() + self.vf_coef * value_loss + self.weight * sensitivity
                with torch.no_grad():
                    log_ratio = log_prob - batch.old_log_prob
                    kls.append(float(((log_ratio.exp() - 1) - log_ratio).mean()))
                for k, v in zip(log, (policy_loss, value_loss, -entropy.mean(), sensitivity)):
                    log[k].append(float(v.detach()))
                if self.target_kl is not None and kls[-1] > 1.5 * self.target_kl:
                    stop = True
                    break
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if stop:
                break
        for k, v in log.items():
            self.logger.record(f"train/{k}", np.mean(v))
        self.logger.record("train/approx_kl", np.mean(kls))
        self.logger.record("train/explained_variance", explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")


def main():
    p = argparse.ArgumentParser(description="Find which inputs of the shortcut world are false clues.")
    p.add_argument("--roads", type=int, default=20)
    p.add_argument("--plans", type=int, default=4, help="fixed driving plans per road")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/causal_discovery.json"))
    a = p.parse_args()
    found = discover(a.roads, a.plans, a.workers, a.seed)
    a.out.write_text(json.dumps(found) + "\n")
    for name, f in found["factors"].items():
        print(name, json.dumps(f))
    print("false inputs:", found["false_inputs"], " never moved:", found["never_moved"])


if __name__ == "__main__":
    main()
