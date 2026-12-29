"""The causal method on camera + LiDAR: the false clue is now part of the picture, so no input can simply be removed.

Slow cars fill one lane and, in training, the lighting always matches that lane. The camera shows both the lighting and
the cars. Every recorded moment is drawn twice, by day and by night, with everything else the same.

0. discover: repeat drives with one thing changed, to see which things change the picture but never the outcome.
1. record: drive with choices that depend only on what the sensors show or on chance, and save both pictures.
2. learn: Q-learning on the recordings (offline reinforcement learning) with the fusion transformer. The causal version
   also asks that the preferred lane stays the same when only the lighting of the picture changes.
3. test: drive unseen roads in normal and in flipped light.
"""
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cmdrive.envs import OUTCOMES, SPLITS
from cmdrive.eval_shortcut import summarise
from cmdrive.fusion import SENSORS, Fusion
from cmdrive.planner import Params, Planner
from cmdrive.sensors import CAM_H, CAM_W, Sensors
from cmdrive.shortcut import DECISION_STEPS, LEFT, MAX_KMH, RIGHT, ShortcutWorld
from cmdrive.watch import set_light

NAMES = ("day", "night", "lidar", "map", "ego", "action", "reward", "done", "blocked", "drive")
KINDS = (np.uint8, np.uint8, np.float16, np.float32, np.float32, np.int8, np.float32, bool, np.int8, np.int32)
METHODS = ("plain", "causal", "usual_fixes", "random_light", "lidar_only", "causal_camera_only", "no_sensors")
ONLY = dict(lidar_only=("lidar",), causal_camera_only=("camera",), no_sensors=())
GAMMA, REWARD_SCALE = 0.95, 100.0
CLOCK, HORIZON = 7, 600  # the own-state number that is unused here holds the share of the time that is gone; steps per drive


class CameraWorld(ShortcutWorld):
    """The shortcut world seen through a front camera and LiDAR points instead of five numbers.

    An observation is (picture, LiDAR sweeps, lane map, own state), as for the fusion model. A lost LiDAR reading has no
    points at all, like an empty road; the camera always works. Our "own lane" in the map is the lane chosen last.
    """

    def __init__(self, split="camera_train", lidar_dropout=0.5, both=False, **more):
        from metadrive.component.sensors.rgb_camera import RGBCamera
        super().__init__(split, lidar_dropout=lidar_dropout, image_observation=True, stack_size=1, norm_pixel=False,
                         window_size=(CAM_W, CAM_H), sensors=dict(rgb_camera=(RGBCamera, CAM_W, CAM_H)), **more)
        self.both = both
        self.body = Planner(self.env, Params(max_kmh=MAX_KMH))  # for the lane map; never asked where cars are
        self.sensors, self.ground = Sensors(self.env, self.body), None

    def reset(self, *, seed=None, options=None):
        """Loading the ground takes seconds and depends only on the road, so it is kept while the road stays the same."""
        same = self.ground is not None and (options or {}).get("road") == self.ground
        if same:
            engine = self.env.engine
            engine.terrain.reset = lambda *_: engine.terrain.attach_to_world(engine.render, engine.physics_world)
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self.ground = self.road
            if same:
                del engine.terrain.reset

    def _sense(self, raw, first=False):
        if first:
            self.body.reset()
            self.sensors.reset()
        else:
            self.sensors.tick()
        return self.sensors.sweeps[-1][0]

    def picture(self, night):
        """What the camera shows now, by night or by day; nothing else changes."""
        dark = min(self.brightness, 1 - self.brightness)  # 0.05-0.35, fixed for each road
        set_light(self.env.engine, night, 0.15 + 0.4 * dark if night else 1.05 - dark)
        self.sensors.sleep(False)
        self.env.engine.graphicsEngine.renderFrame()
        seen = self.sensors.image().copy()
        self.sensors.sleep(True)
        return seen

    def _see(self):
        m = self.body.m
        m.s = [path.locate(self.env.agent.position)[0] for path in self.body.paths]
        cloud = self.sensors.lidar()
        self.blind = bool(self.fog.random() < self.lidar_dropout)
        if self.blind:
            cloud[:] = 0
        image = (self.picture(False), self.picture(True)) if self.both else self.picture(self.night)
        ego = self.sensors.ego()
        ego[CLOCK] = self.steps / HORIZON
        return image, cloud, self.sensors.map(), ego

    def step(self, action):
        self.body.m.lane = int(action)
        return super().step(action)


def clocks(done):
    """The clock of every recorded moment. How much reward is still to come depends mostly on the time left; without a
    clock that hides the small difference between the lanes."""
    first = np.r_[0, np.flatnonzero(done) + 1]
    drive = np.r_[0, np.cumsum(done)[:-1]]
    return ((np.arange(len(done)) - first[drive]) * DECISION_STEPS / HORIZON).astype(np.float32)


# ---- 1. record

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


def record(job):
    """Drives with both pictures of every moment. The choices never use hidden facts, which would bias what is learned."""
    roads, seed, each = job
    torch.set_num_threads(1)
    rng, world, rows = np.random.default_rng([23, seed]), CameraWorld("camera_train", both=True), []
    try:
        for drive in range(each * len(roads)):
            obs, _ = world.reset(options=dict(road=roads[drive // each], blocked=int(rng.integers(2)), night=False))
            world.fog = rng  # otherwise every drive on a road would lose the same LiDAR readings
            careful, stay, done = rng.random() < 0.6, rng.uniform(0.3, 0.95), False
            chance = rng.choice([0.1, 0.3, 0.5])
            while not done:
                lane = world.body.m.lane
                move = rule(obs[1], obs[2], rng) if careful and rng.random() > chance else None
                if move is not None:
                    action = int(np.clip(lane + move, LEFT, RIGHT))
                else:
                    action = lane if rng.random() < stay else int(rng.integers(2))
                new, reward, term, trunc, info = world.step(action)
                done = term or trunc
                rows.append((*obs[0], *obs[1:], action, reward, done, world.blocked, seed * 1000 + drive))
                obs = new
    finally:
        world.close()
    return [np.stack([np.asarray(r[i], t) for r in rows]) for i, t in enumerate(KINDS)]


def gather(out, roads, each, workers=3, chunk=10):
    out.mkdir(parents=True, exist_ok=True)
    first, count = SPLITS["camera_train"]
    ids = list(range(first, first + min(roads, count)))
    jobs = [(ids[i:i + chunk], i // chunk, each) for i in range(0, len(ids), chunk)]
    t, sizes = time.time(), []
    while (out / f"{NAMES[-1]}.{len(sizes)}.npy").exists():  # carry on after an interruption
        sizes.append(len(np.load(out / f"{NAMES[-1]}.{len(sizes)}.npy")))
    # a fresh process per part, since a simulator's memory grows; ProcessPoolExecutor can hang when it replaces processes
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for part in pool.imap(record, jobs[len(sizes):]):  # straight to disk: together the pictures are too big for memory
            for name, x in zip(NAMES, part):
                np.save(out / f"{name}.{len(sizes)}.npy", x)
            sizes.append(len(part[0]))
            print(f"{len(sizes)}/{len(jobs)} parts, {sum(sizes)} moments, {time.time() - t:.0f} s", flush=True)
    for name in NAMES:
        whole, at = None, 0
        for k, size in enumerate(sizes):
            x = np.load(out / f"{name}.{k}.npy")
            if whole is None:
                whole = np.lib.format.open_memmap(out / f"{name}.npy", "w+", x.dtype, (sum(sizes), *x.shape[1:]))
            whole[at:at + size] = x
            at += size
        whole.flush()
        for k in range(len(sizes)):
            (out / f"{name}.{k}.npy").unlink()
    print(f"{sum(sizes)} moments from {len(ids) * each} drives in {(time.time() - t) / 60:.1f} min")


def compare(job):
    """Drive the same plan again with one thing changed: how much do the sensors and the reward change?"""
    roads, seed = job
    torch.set_num_threads(1)
    rng, world, rows = np.random.default_rng([37, seed]), CameraWorld("camera_train", lidar_dropout=0.0), []

    def go(road, plan, **what):
        obs, _ = world.reset(options=dict(road=road, **what))
        seen, total, done = [obs], 0.0, False
        for action in plan:
            obs, reward, term, trunc, info = world.step(action)
            total += reward
            seen.append(obs)
            done = term or trunc
            if done:
                break
        return seen, total, bool(info["arrive_dest"])

    try:
        for road in roads:
            lane = int(rng.integers(2))
            plan = [lane if rng.random() < 0.8 else 1 - lane for _ in range(20)]
            base = dict(blocked=int(rng.integers(2)), night=bool(rng.integers(2)))
            a = go(road, plan, **base)
            for name, change in dict(nothing={}, light=dict(night=not base["night"]), slow_lane=dict(blocked=1 - base["blocked"])).items():
                b = go(road, plan, **(base | change))
                both = list(zip(a[0], b[0]))
                rows.append(dict(road=road, changed=name, reward=abs(a[1] - b[1]), outcome=a[2] != b[2],
                                 picture=float(np.mean([np.abs(x[0].astype(float) - y[0]).mean() for x, y in both])),
                                 lidar=float(np.mean([np.abs(x[1][..., 2] - y[1][..., 2]).mean() for x, y in both]))))
    finally:
        world.close()
    return rows


def discover(out, roads=30, workers=3):
    first = SPLITS["camera_train"][0]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(compare, [(list(range(first + i, first + roads, workers)), i) for i in range(workers)]) for r in part]
    names, table = ("nothing", "light", "slow_lane"), {}
    for name in names:
        of = [r for r in rows if r["changed"] == name]
        table[name] = dict(drives=len(of), reward_change=round(float(np.mean([r["reward"] for r in of])), 3), outcomes_changed=sum(r["outcome"] for r in of),
                           picture_change=round(float(np.mean([r["picture"] for r in of])), 2), lidar_change=round(float(np.mean([r["lidar"] for r in of])), 4))
    noise = table["nothing"]["reward_change"]
    false = [n for n in names[1:] if table[n]["outcomes_changed"] == 0 and table[n]["reward_change"] < max(1.0, 3 * noise) and table[n]["picture_change"] > 1.0]
    out.write_text(json.dumps(dict(table=table, false_factors=false, drives=rows), indent=1) + "\n")
    print(json.dumps(dict(table=table, false_factors=false), indent=1))


# ---- 2. learn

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


def start_from(model, file):
    """Begin with the eyes of the city fusion model: everything except the final answers."""
    saved = torch.load(file, map_location="cpu", weights_only=True)["model"]
    missing, _ = model.load_state_dict({k: v for k, v in saved.items() if k in model.state_dict()}, strict=False)
    assert all(k.startswith(("value", "lead")) for k in missing), missing


def learn(data, out, method, seed=0, steps=3000, batch=128, weight=1.0, start="models/fusion.pt", device=None, lr=3e-4, speed=False):
    assert method in METHODS
    torch.manual_seed(seed)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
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

    def see(i, flip=False):
        pictures = np.where((night[i] ^ flip)[:, None, None, None], d["night"][i], d["day"][i])
        return put(pictures), put(d["lidar"][i].astype(np.float32)), put(d["map"][i]), put(d["ego"][i])

    for step in range(steps):
        i = np.sort(rng.choice(n, batch, replace=False))
        done = put(d["done"][i])
        now, after = see(i), see(np.minimum(i + 1, n - 1))
        if method == "usual_fixes":  # random brightness and contrast, the everyday remedy
            shape = (batch, 1, 1, 1)
            now = ((now[0].float() * (0.4 + 1.2 * torch.rand(shape, device=device)) + 60 * torch.rand(shape, device=device) - 30).clamp(0, 255), *now[1:])
        with torch.no_grad():
            v, lead = slow(*after)
            ahead = v + lead.abs() / 2
            goal = put(d["reward"][i]) / REWARD_SCALE + GAMMA * ahead * (~done)
        action = put(d["action"][i].astype(np.float32)) * 2 - 1
        v, lead = model(*now)
        loss = F.smooth_l1_loss(v + action * lead / 2, goal, beta=0.5)
        gap = torch.zeros((), device=device)
        if causal:  # the same moment in the other light must give the same preference
            _, other = model(*see(i, flip=True))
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
                _, b = slow(*see(i, flip=True))
            log.append(dict(step=step + 1, seconds=round(time.time() - t), loss=round(float(loss.detach()), 4), twin_gap=round(float(gap.detach()), 4), value=round(float(v.detach().mean()), 2),
                            changes_mind=round(float(((a > 0) != (b > 0)).float().mean()), 3)))
            print(json.dumps(log[-1]), flush=True)
            if device == "mps":
                torch.mps.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model={k: v.cpu() for k, v in slow.state_dict().items()}, sensors=list(model.sensors), level=model.level, speed=speed,
                    method=method, seed=seed, steps=steps, moments=n), out)


def load(file):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    model = LaneChoice(saved["sensors"], saved["level"], saved.get("speed", True))
    model.load_state_dict(saved["model"])
    return model.eval()


# ---- 3. test

def pick(model, obs):
    with torch.inference_mode():
        return int(model(*[torch.as_tensor(x)[None] for x in obs])[1][0] > 0)


def drive(job):
    file, split, roads, dropout = job
    torch.set_num_threads(1)
    model, world, rows = load(file), CameraWorld(split, lidar_dropout=dropout), []
    try:
        for road in roads:
            for aligned in (True, False):
                obs, _ = world.reset(options=dict(road=road, aligned=aligned))
                done = False
                while not done:
                    obs, _, term, trunc, info = world.step(pick(model, obs))
                    done = term or trunc
                rows.append(dict(road=road, aligned=aligned, blocked_lane=world.blocked, seconds=world.steps / 10,
                                 blocked_share=float(info["blocked_share"]), **{k: bool(info[k]) for k in OUTCOMES}))
    finally:
        world.close()
    return rows


def test(file, split="check", roads=None, workers=3, dropout=0.5):
    first, count = SPLITS[split]
    ids = list(range(first, first + min(roads or count, count)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = sorted((r for part in pool.map(drive, [(str(file), split, ids[i::workers], dropout) for i in range(workers)]) for r in part),
                      key=lambda r: (r["road"], not r["aligned"]))
    return dict(model=str(file), split=split, lidar_dropout=dropout, normal=summarise(rows[::2]), flipped=summarise(rows[1::2]), episodes=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    g = sub.add_parser("record")
    g.add_argument("--out", type=Path, default=Path("runs/camera/drives"))
    g.add_argument("--roads", type=int, default=400)
    g.add_argument("--each", type=int, default=5, help="drives on every road")
    g.add_argument("--workers", type=int, default=3)
    g = sub.add_parser("discover")
    g.add_argument("--out", type=Path, default=Path("results/camera_discovery.json"))
    g = sub.add_parser("learn")
    g.add_argument("method", choices=METHODS)
    g.add_argument("--data", type=Path, default=Path("runs/camera/drives"))
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--steps", type=int, default=3000)
    g.add_argument("--weight", type=float, default=1.0, help="how strongly a changed preference is penalised")
    g.add_argument("--speed", action="store_true", help="show the model its own speed, as in the first version")
    g = sub.add_parser("test")
    g.add_argument("model", type=Path)
    g.add_argument("--split", choices=SPLITS, default="check")
    g.add_argument("--roads", type=int)
    g.add_argument("--workers", type=int, default=3)
    g.add_argument("--lidar-dropout", type=float, default=0.5)
    g.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.do == "record":
        gather(a.out, a.roads, a.each, a.workers)
    elif a.do == "discover":
        discover(a.out)
    elif a.do == "learn":
        if a.method.startswith("causal"):  # the twin pictures differ in the light, so discovery must have cleared it
            assert json.loads(Path("results/camera_discovery.json").read_text())["false_factors"] == ["light"]
        learn(a.data, a.out, a.method, a.seed, a.steps, weight=a.weight, speed=a.speed)
    else:
        r = test(a.model, a.split, a.roads, a.workers, a.lidar_dropout)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
