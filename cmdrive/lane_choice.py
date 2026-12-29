"""The lane choice from camera, LiDAR and a lane map: the model, the simple rule it practises with, and how it learns.

Nothing here needs a simulator, so the same code runs with MetaDrive (camera_causal.py) and with CARLA (carla_causal.py).
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cmdrive.fusion import SENSORS, Fusion

LEFT, RIGHT = 0, 1
DECISION_STEPS = 30  # simulator steps of 0.1 s per lane choice
NAMES = ("day", "night", "lidar", "map", "ego", "action", "reward", "done", "blocked", "drive")
KINDS = (np.uint8, np.uint8, np.float16, np.float32, np.float32, np.int8, np.float32, bool, np.int8, np.int32)
METHODS = ("plain", "causal", "usual_fixes", "random_light", "lidar_only", "causal_camera_only", "no_sensors")
ONLY = dict(lidar_only=("lidar",), causal_camera_only=("camera",), no_sensors=())
GAMMA, REWARD_SCALE = 0.95, 100.0
CLOCK, HORIZON = 7, 600  # the own-state number that is unused here holds the share of the time that is gone; steps per drive


def clocks(done):
    """The clock of every recorded moment. How much reward is still to come depends mostly on the time left; without a
    clock that hides the small difference between the lanes."""
    first = np.r_[0, np.flatnonzero(done) + 1]
    drive = np.r_[0, np.cumsum(done)[:-1]]
    return ((np.arange(len(done)) - first[drive]) * DECISION_STEPS / HORIZON).astype(np.float32)


def rule(cloud, lanes, rng):
    """Stay in the lane unless LiDAR shows something in it and more room in the other one; None if it shows nothing."""
    spots = lanes.reshape(3, 6, 12)[:, :, :8].reshape(3, 24, 2) * 50
    room = []
    for lane in range(3):
        if lanes.reshape(3, 6, 12)[lane, 0, 8] == 0:
            room.append(-1.0)
            continue
        hits = cloud[0][cloud[0, :, 2] > 0, :2]
        near = np.linalg.norm(hits[:, None] - spots[lane][None], axis=-1) if len(hits) else np.full((1, 24), 99.0)
        i = np.nonzero((near < 1.5).any(0))[0]
        room.append(float(i[0]) if len(i) else 24.0)
    other = 0 if room[0] >= 0 else 2
    return None if room[1] == room[other] else (0 if room[1] >= room[other] else (-1 if other == 0 else 1))


class LaneChoice(Fusion):
    """The fusion transformer with one answer per lane: how much reward to expect from choosing it."""

    brief = True

    def __init__(self, sensors=SENSORS, level=False, speed=False):
        super().__init__(sensors)
        del self.accel, self.move
        self.speed = speed  # own speed gives the slow lane away: 16 km/h in it and 27 in the other. Hidden, so it has to look
        self.level = level  # even out the brightness and contrast of every picture first
        self.value, self.lead = nn.Linear(self.map[-1].out_features, 1), nn.Linear(self.map[-1].out_features, 1)

    def forward(self, image, points, lanes, ego):
        """(value of the moment, how much better right is than left), in units of REWARD_SCALE."""
        if self.level:
            image = image.float()
            image = (image - image.mean((1, 2), keepdim=True)) / (image.std((1, 2), keepdim=True) + 5) * 50 + 127.5
        if not self.speed:
            ego = torch.cat([torch.zeros_like(ego[:, :1]), ego[:, 1:]], 1)
        x = self.mixed(image, points, lanes, ego)
        return self.value(x)[:, 0], self.lead(x)[:, 0]


def mirrored(image, points, lanes, ego):
    """The same moment on a road mirrored left to right. The free lane is then the other one."""
    ego = ego[:, [0, 1, 2, 3, 4, 6, 5, 7]] * ego.new_tensor([1, -1, -1, 1, 1, 1, 1, 1])  # place in the lane, turn; leftmost and rightmost lane swap
    lanes = lanes.unflatten(1, (3, -1)).flip(1).flatten(1, 2).clone()
    lanes[..., 1:8:2] *= -1
    return image.flip(2), points * points.new_tensor([1, -1, 1]), lanes, ego


def start_from(model, file):
    """Begin with the eyes of the city fusion model: everything except the final answers."""
    saved = torch.load(file, map_location="cpu", weights_only=True)["model"]
    missing, _ = model.load_state_dict({k: v for k, v in saved.items() if k in model.state_dict()}, strict=False)
    assert all(k.startswith(("value", "lead")) for k in missing), missing


def learn(data, out, method, seed=0, steps=3000, batch=128, weight=1.0, start="models/fusion.pt", device=None, lr=3e-4, speed=False, mirror=False):
    assert method in METHODS
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    d = {n: np.load(Path(data) / f"{n}.npy", mmap_mode="r" if n in ("day", "night", "lidar") else None) for n in NAMES}
    n = len(d["action"])
    d["ego"][:, CLOCK] = clocks(d["done"])
    # the light of each drive: it always matches the blocked lane, except for the policy trained with random light
    night = d["blocked"] == LEFT
    if method == "random_light":
        night = np.random.default_rng([29, seed]).random(int(d["drive"].max()) + 1)[d["drive"]] < 0.5
    causal = method.startswith("causal")
    model = LaneChoice(ONLY.get(method, SENSORS), method == "usual_fixes", speed)
    if start:
        start_from(model, start)
    model.to(device)
    slow = copy.deepcopy(model).eval().requires_grad_(False)  # a slowly following copy gives the targets, and is what we keep
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    rng, t, log = np.random.default_rng([31, seed]), time.time(), []
    put = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)

    def see(i, flip=False, turn=None):
        dark = night[i] ^ flip
        if turn is not None and method != "random_light":
            dark = dark ^ turn  # on a mirrored road the other lane is blocked, so the light that goes with it changes too
        pictures = np.where(dark[:, None, None, None], d["night"][i], d["day"][i])
        seen = put(pictures), put(d["lidar"][i].astype(np.float32)), put(d["map"][i]), put(d["ego"][i])
        if turn is None:
            return seen
        t = put(turn)
        return tuple(torch.where(t.view(-1, *[1] * (x.dim() - 1)), y, x) for x, y in zip(seen, mirrored(*seen)))

    for step in range(steps):
        i = np.sort(rng.choice(n, batch, replace=False))
        done = put(d["done"][i])
        turn = rng.random(batch) < 0.5 if mirror else None
        now, after = see(i, turn=turn), see(np.minimum(i + 1, n - 1), turn=turn)
        if method == "usual_fixes":  # random brightness and contrast, the everyday remedy
            shape = (batch, 1, 1, 1)
            now = ((now[0].float() * (0.4 + 1.2 * torch.rand(shape, device=device)) + 60 * torch.rand(shape, device=device) - 30).clamp(0, 255), *now[1:])
        with torch.no_grad():
            v, lead = slow(*after)
            ahead = v + lead.abs() / 2
            goal = put(d["reward"][i]) / REWARD_SCALE + GAMMA * ahead * (~done)
        action = put((d["action"][i] if turn is None else np.where(turn, 1 - d["action"][i], d["action"][i])).astype(np.float32)) * 2 - 1
        v, lead = model(*now)
        loss = F.smooth_l1_loss(v + action * lead / 2, goal, beta=0.5)
        gap = torch.zeros((), device=device)
        if causal:  # the same moment in the other light must give the same preference
            _, other = model(*see(i, flip=True, turn=turn))
            gap = (lead - other).square().mean()
        opt.zero_grad(set_to_none=True)
        (loss + weight * gap).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        with torch.no_grad():
            for a, b in zip(slow.parameters(), model.parameters()):
                a.lerp_(b, max(0.01, 10 / (10 + step)))  # quickly at first, so that it forgets the start
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                _, a = slow(*now)
                _, b = slow(*see(i, flip=True, turn=turn))
            log.append(dict(step=step + 1, seconds=round(time.time() - t), loss=round(float(loss.detach()), 4), twin_gap=round(float(gap.detach()), 4), value=round(float(v.detach().mean()), 2),
                            changes_mind=round(float(((a > 0) != (b > 0)).float().mean()), 3), picks_right=round(float((a > 0).float().mean()), 2)))
            print(json.dumps(log[-1]), flush=True)
            if device == "mps":
                torch.mps.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model={k: v.cpu() for k, v in slow.state_dict().items()}, sensors=list(model.sensors), level=model.level, speed=speed,
                    method=method, seed=seed, steps=steps, moments=n, mirror=mirror), out)


def load(file):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    model = LaneChoice(saved["sensors"], saved["level"], saved.get("speed", True))
    model.load_state_dict(saved["model"])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description="Learn a lane choice from recordings.")
    p.add_argument("method", choices=METHODS)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", default="models/fusion.pt", help="model to begin from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--mirror", action="store_true", help="also learn from every road mirrored left to right")
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    learn(a.data, a.out, a.method, a.seed, a.steps, a.batch, start=a.start, mirror=a.mirror, lr=a.lr)


if __name__ == "__main__":
    main()
