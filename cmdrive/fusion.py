"""Camera, LiDAR and map fusion: a small transformer that picks our acceleration and lane from sensors alone.

It learns from the planner, which knows where every car is. First the planner drives and the model copies it. Then the
model drives, and the planner says what it would have done instead (DAgger), so the model also learns to recover.
"""
import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cmdrive.planner import Params, Planner
from cmdrive.sensors import EGO, LANES, MAP_FEATURES, PAST, POINTS, REACH, SEGMENTS, SPACING, Sensors, camera_world

ACCELS = (-8.0, -4.0, -2.5, -1.5, -0.8, 0.0, 0.8, 1.5)  # m/s^2
EVERY = 2  # simulator steps of 0.1 s per decision
KEEP = 2  # record every second decision
SENSORS = ("camera", "lidar")
GRID, CELL = 64, 1.5  # LiDAR cells around us, metres per cell
FINE, FINE_CELL, BEHIND = 96, 0.75, 24.0  # the sharper view used with paths: 24 m behind to 48 m ahead, 36 m to each side


class Fusion(nn.Module):
    brief = False  # average the LiDAR tokens in blocks of 2 x 2: coarser, and several times faster

    def __init__(self, sensors=SENSORS, width=96, layers=3, paths=True):
        """paths: draw the lanes we may drive into the LiDAR view, so it shows directly what is in or heading for our way."""
        super().__init__()
        self.sensors, self.paths = tuple(sensors), paths

        def convs(inputs, sizes):
            parts, n = [], inputs
            for m in sizes:
                parts += [nn.Conv2d(n, m, 3, stride=2, padding=1), nn.GroupNorm(8, m), nn.GELU()]
                n = m
            return nn.Sequential(*parts)

        self.camera = convs(3, (24, 48, 96, width))  # 54 x 96 -> 4 x 6 tokens
        self.lidar = convs(len(PAST) + LANES * paths, (24, 48, width))  # 64 x 64 -> 8 x 8 tokens, or 96 x 96 -> 12 x 12
        self.map = nn.Sequential(nn.Linear(MAP_FEATURES, width), nn.GELU(), nn.Linear(width, width))
        self.ego = nn.Sequential(nn.Linear(EGO, width), nn.GELU(), nn.Linear(width, width))
        place = lambda n: nn.Parameter(torch.randn(n, width) * 0.02)
        self.place = nn.ParameterDict(dict(camera=place(24), lidar=place(144 if paths else 64), map=place(LANES * SEGMENTS), ego=place(1)))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        self.accel, self.move = nn.Linear(width, len(ACCELS)), nn.Linear(width, 3)

    @staticmethod
    def grid(points):
        """LiDAR points (batch, sweeps, rays, x y hit) -> cells (batch, sweeps, GRID, GRID)."""
        b, k, n, _ = points.shape
        cell = (points[..., :2] / CELL + GRID / 2).floor().long()
        hit = (points[..., 2] > 0) & ((cell >= 0) & (cell < GRID)).all(-1)
        where = cell[..., 0].clamp(0, GRID - 1) * GRID + cell[..., 1].clamp(0, GRID - 1)
        return torch.zeros(b, k, GRID * GRID, device=points.device).scatter_add_(2, where, hit.float()).clamp(max=3).view(b, k, GRID, GRID)

    @staticmethod
    def fine(x, y):
        """Cell number of each position, and whether it is inside the sharper view."""
        i, j = ((x + BEHIND) / FINE_CELL).floor().long(), (y / FINE_CELL + FINE / 2).floor().long()
        inside = (i >= 0) & (i < FINE) & (j >= 0) & (j < FINE)
        return i.clamp(0, FINE - 1) * FINE + j.clamp(0, FINE - 1), inside

    @classmethod
    def view(cls, points, lanes):
        """The LiDAR sweeps and the strip our car would cover on each lane: (batch, sweeps + lanes, FINE, FINE).

        The strip fades from 1 at our car to 0 at the end of the map, which says how soon we would be there.
        """
        b, device = len(points), points.device
        where, inside = cls.fine(points[..., 0], points[..., 1])
        hits = torch.zeros(b, len(PAST), FINE * FINE, device=device).scatter_add_(2, where, ((points[..., 2] > 0) & inside).float()).clamp(max=3)
        spots = lanes[..., :2 * POINTS].reshape(b, LANES, SEGMENTS * POINTS, 2) * REACH
        known = lanes[..., -4].reshape(b, LANES, SEGMENTS)[..., :1]
        a, step = spots[:, :, :-1, None], (spots[:, :, 1:] - spots[:, :, :-1])[:, :, :, None]
        t = torch.arange(5, device=device).view(1, 1, 1, 5, 1) / 5
        line = (a + t * step).flatten(2, 3)  # a point every 0.5 m
        side = (step / step.norm(dim=-1, keepdim=True).clamp(min=1e-3)).expand(-1, -1, -1, 5, -1).flatten(2, 3)
        side = torch.stack([-side[..., 1], side[..., 0]], -1)
        across = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device).view(1, 1, 1, 5, 1)
        strip = (line[:, :, :, None] + across * side[:, :, :, None])
        n = line.shape[2]
        soon = (1 - torch.arange(n, device=device) * SPACING / 5 / 60).view(1, 1, n, 1).expand(b, LANES, n, 5)
        where, inside = cls.fine(strip[..., 0], strip[..., 1])
        soon = (soon * inside * known[..., None]).flatten(2)
        drawn = torch.zeros(b, LANES, FINE * FINE, device=device).scatter_reduce_(2, where.flatten(2), soon, "amax")
        return torch.cat([hits, drawn], 1).view(b, -1, FINE, FINE)

    def mixed(self, image, points, lanes, ego, off=None):
        """One summary of all sensors. off: (batch, 2) true where the camera or LiDAR is missing."""
        b = len(ego)
        tokens = [self.ego(ego)[:, None] + self.place["ego"], self.map(lanes) + self.place["map"]]
        hidden = [torch.zeros(b, 1, dtype=torch.bool, device=ego.device), lanes[..., -4] == 0]
        if off is None:
            off = torch.zeros(b, 2, dtype=torch.bool, device=ego.device)
        for i, name in enumerate(SENSORS):
            if name in self.sensors:
                x = self.camera(image.permute(0, 3, 1, 2).float() / 127.5 - 1) if name == "camera" else self.lidar(self.view(points.float(), lanes) if self.paths else self.grid(points.float()))
                x = x + self.place[name].T.view(1, -1, *x.shape[2:])
                if self.brief and name == "lidar":
                    x = F.avg_pool2d(x, 2)
                tokens.append(x.flatten(2).transpose(1, 2))
                hidden.append(off[:, i:i + 1].expand(b, tokens[-1].shape[1]))
        return self.mix(torch.cat(tokens, 1), src_key_padding_mask=torch.cat(hidden, 1))[:, 0]

    def forward(self, *seen):
        x = self.mixed(*seen)
        return self.accel(x), self.move(x)


def choose(p, careful=1.0):
    """One acceleration from the chance of each choice. A plain mean turns "brake hard or carry on" into a weak brake,
    so with careful > 1 every choice that brakes hard counts that many times as much."""
    bins = torch.tensor(ACCELS)
    p = p * torch.where(bins <= -1.5, careful, 1.0)
    return float(p @ bins / p.sum())


def load(file):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    model = Fusion(saved["sensors"], paths=saved.get("paths", False))
    model.load_state_dict(saved["model"])
    return model.eval()


class Driver:
    """Drives on decisions from the model (or from the planner, to collect data). Steering follows the lane map."""

    def __init__(self, env, model=None, off=(), max_kmh=30.0, teacher=False, careful=1.0):
        self.careful = careful
        self.env, self.model, self.off = env, model, torch.tensor([[s in off for s in SENSORS]])
        self.body = Planner(env, Params(max_kmh=max_kmh))  # map, steering and our own state; never asked where cars are
        self.teacher = Planner(env, Params(max_kmh=max_kmh)) if teacher or model is None else None
        self.sensors, self.log = Sensors(env, self.body), None

    def reset(self):
        self.body.reset()
        self.sensors.still, self.n, self.wish = 0.0, 0, 0.0
        self.sensors.reset()
        self.body.why = {self.body.m.lane: "model"}
        if self.teacher:
            self.teacher.reset()

    def advice(self):
        """What the planner would do from here: (acceleration, lane move)."""
        t, m = self.teacher, self.body.m
        waited, blocked, hold = t.m.waited, t.m.blocked, t.m.hold
        t.m = copy.deepcopy(m)
        t.m.waited, t.m.blocked, t.m.hold = waited, blocked, hold
        a = t.plan()[0]
        t.m.waited += (EVERY - 1) * 0.1 * (t.m.waited > waited)  # it is asked less often than it expects
        t.m.blocked += (EVERY - 1) * 0.1 * (t.m.blocked > blocked)
        return a, int(np.clip(t.m.lane - m.lane, -1, 1))

    def ask(self):
        s = self.sensors
        seen = s.image(), s.lidar(), s.map(), s.ego()
        label = self.advice() if self.teacher else None
        if self.log is not None and (self.n % (EVERY * KEEP) == 0 or label[1]):  # every lane change, they are rare
            self.log.append((*seen, *label))
        if self.model is None:
            return label
        with torch.inference_mode():
            accel, move = self.model(*[torch.as_tensor(x)[None] for x in seen], self.off)
        return choose(accel[0].softmax(-1), self.careful), int(move[0].argmax()) - 1

    def act(self):
        p, m, me = self.body, self.body.m, self.env.agent
        if self.n:
            self.sensors.tick()
        v = float(me.speed)
        spots = [path.locate(me.position, m.s[i]) for i, path in enumerate(p.paths)]
        m.s = [s for s, _ in spots]
        m.since_change += 0.1
        self.sensors.still = self.sensors.still + 0.1 if v < 0.5 else 0.0
        m.blocked = self.sensors.still
        if m.changing and abs(spots[m.lane][1]) < 0.3:
            m.changing, m.since_change = False, 0.0
        if self.n % EVERY == 0:
            self.wish, move = self.ask()
            to = m.lane + move
            if move and 0 <= to < len(p.paths):
                old = min(range(len(spots)), key=lambda i: abs(spots[i][1]))
                if (m.changing and to == old) or (not m.changing and p._may_change(spots, v, math.inf)):
                    m.lane, m.changing, m.offset = to, True, spots[to][1]
        a = self.wish
        if a > -3.0:  # comfortable: limit how fast the push changes, as the planner does
            before = max(m.accel, 0.0) if v < 0.3 else m.accel
            up = p.p.jerk_up if before > -0.5 else p.p.jerk_release
            a = float(np.clip(a, before - p.p.jerk_down * 0.1, before + up * 0.1))
        m.accel = a
        p.why = {m.lane: f"model {self.wish:.1f}"}
        self.n += 1
        self.sensors.sleep(self.n % EVERY != 0)  # draw only the picture the next decision needs
        s, off = spots[m.lane]
        return np.array([p._steer(s, off, v), p._pedal(a, v)])


def driver_for(env, name, max_kmh=30.0, teacher=False):
    """A driver by name: model.pt, model.pt:camera (that sensor off), model.pt:careful=3, or teacher.pt for the planner."""
    file, *more = name.split(":")
    careful = [float(x.split("=")[1]) for x in more if x.startswith("careful=")]
    off = [x for x in more if "=" not in x]
    assert set(off) <= set(SENSORS), f"unknown option in {name}"
    return Driver(env, None if file == "teacher.pt" else load(file), off, max_kmh, teacher, careful[0] if careful else 1.0)


def collect(job):
    """Drive some roads and record what the sensors saw with what the planner would do."""
    from cmdrive.eval_city import clear_start  # needs MetaDrive, which the CARLA machine does not have

    kind, seeds, file, rng = job
    torch.set_num_threads(1)
    env, log, ends = camera_world(kind, "train"), [], []
    driver = driver_for(env, file or "teacher.pt", teacher=True)
    chance = np.random.default_rng(rng)
    try:
        for seed in seeds:
            env.reset(seed=int(seed))
            clear_start(env)
            driver.reset()
            driver.log, done, still, push = [], False, 0, 0.0
            shake = 0.0 if file else 0.6  # the planner itself is nudged now and then, so there is something to recover from
            while not done:
                action = driver.act()
                if shake and driver.n % 40 < 5:
                    action[1] = np.clip(action[1] + push, -1, 1)
                elif shake:
                    push = chance.uniform(-shake, shake) * (chance.random() < 0.5)
                _, _, term, trunc, info = env.step(action)
                still = still + 1 if env.agent.speed < 0.5 else 0
                done = term or trunc or still > 300
            log += driver.log
            ends.append("arrived" if info["arrive_dest"] else "crash" if info["crash"] else "off road" if info["out_of_road"] else "time")
    finally:
        env.close()
    kinds = (np.uint8, np.float16, np.float16, np.float32, np.float32, np.int8)
    return [np.stack([np.asarray(row[i], t) for row in log]) for i, t in enumerate(kinds)], ends


NAMES = ("image", "lidar", "map", "ego", "accel", "move")


def gather(out, drives, file, rng, workers=2, roads=4):
    """Record `drives` drives spread evenly over the kinds of traffic."""
    from cmdrive.eval_city import SCENARIOS

    pick = np.random.default_rng(rng)
    each = max(1, drives // len(SCENARIOS))
    seeds = {k: 1000 + pick.choice(180, each, replace=False) for k in SCENARIOS}  # 1180-1199 are for checking
    jobs = [(k, seeds[k][i:i + roads], file, rng * 1000 + i) for i in range(0, each, roads) for k in SCENARIOS]
    t, parts, ends = time.time(), [], []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:  # a simulator's memory grows with every road
        for data, end in pool.map(collect, jobs):
            parts.append(data)
            ends += end
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{n: np.concatenate([p[i] for p in parts]) for i, n in enumerate(NAMES)})
    print(f"{out.name}: {sum(len(p[0]) for p in parts)} moments from {len(ends)} drives in {(time.time() - t) / 60:.1f} min;",
          {k: ends.count(k) for k in sorted(set(ends))}, flush=True)


def soft(a):
    """An acceleration as weights on the two nearest choices."""
    bins = torch.tensor(ACCELS)
    a = a.clamp(bins[0], bins[-1])
    hi = torch.searchsorted(bins, a).clamp(1, len(bins) - 1)
    w = (a - bins[hi - 1]) / (bins[hi] - bins[hi - 1])
    return torch.zeros(len(a), len(bins)).scatter_(1, hi[:, None], w[:, None]).scatter_(1, hi[:, None] - 1, 1 - w[:, None])


def joined(files):
    """The recordings as one array per name, read from disk when needed: they do not fit in 8 GB next to everything else."""
    files = [Path(f) for f in files]
    folder = files[0].parent / "joined" / "_".join(f.stem for f in files)
    done = folder / "done"
    stamp = json.dumps([[str(f), f.stat().st_size, f.stat().st_mtime] for f in files])
    if not done.exists() or done.read_text() != stamp:
        folder.mkdir(parents=True, exist_ok=True)
        done.unlink(missing_ok=True)
        sizes = [len(np.load(f)["move"]) for f in files]
        for name in NAMES:
            whole, at = None, 0
            for f, size in zip(files, sizes):
                part = np.load(f)[name]
                if whole is None:
                    whole = np.lib.format.open_memmap(folder / f"{name}.npy", "w+", part.dtype, (sum(sizes), *part.shape[1:]))
                whole[at:at + size] = part
                at += size
            whole.flush()
        done.write_text(stamp)
    return [np.load(folder / f"{n}.npy", mmap_mode="c" if n in ("image", "lidar") else None) for n in NAMES]


def train(files, out, sensors=SENSORS, epochs=12, seed=0, start=None, device=None, batch=256, paths=True, share=1.0):
    torch.manual_seed(seed)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    data = [torch.from_numpy(x) for x in joined(files)]
    image, points, lanes, ego, accel, move = data
    goal, move = soft(accel), move.long() + 1
    n = len(ego)
    test = torch.zeros(n, dtype=torch.bool)
    for at in range(0, n, 2000):  # stretches held back to see whether it learns or memorises
        test[at:at + 200] = True
    rows, held = torch.nonzero(~test)[:, 0], torch.nonzero(test)[:, 0]
    rows = rows[torch.randperm(len(rows))[:int(share * len(rows))]]
    # braking and lane changes are rare but matter most
    weight = 1.0 + 2.0 * (accel < -1.0) + 2.0 * (accel < -3.0)
    rarity = torch.tensor([15.0, 1.0, 15.0])
    model = Fusion(sensors, paths=paths)
    if start:
        model.load_state_dict(torch.load(start, map_location="cpu", weights_only=True)["model"])
    model.to(device)
    steady = torch.optim.swa_utils.AveragedModel(model, avg_fn=lambda old, new, n: old + (new - old) * max(0.002, 9 / (10 + n)))  # averaged weights memorise less
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05)
    steps = epochs * (len(rows) // batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=0.15)

    def run(idx, off=None, vary=False, net=model):
        put = lambda x: x[idx].to(device)
        see, cloud = put(image), put(points).float()
        if vary:  # other brightness, and LiDAR that is a little off and loses rays, so that it cannot memorise the drives
            see = see.float() * (0.6 + 0.8 * torch.rand(len(idx), 1, 1, 1, device=device))
            see = see.clamp(0, 255)
            cloud[..., :2] += 0.1 * torch.randn_like(cloud[..., :2])
            cloud[..., 2] *= torch.rand_like(cloud[..., 2]) > 0.1
        a, m = net(see, cloud, put(lanes).float(), put(ego), off)
        la = -(put(goal) * a.log_softmax(-1)).sum(-1)
        lm = F.cross_entropy(m, put(move), rarity.to(device), reduction="none")
        return (la * put(weight)).mean() + 0.5 * lm.mean(), a, m

    t = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in rows[torch.randperm(len(rows))][:len(rows) // batch * batch].split(batch):
            off = None
            if len(sensors) == 2:  # hide one sensor now and then, so the model does not lean on either
                r = torch.rand(batch)
                off = torch.stack([r < 0.15, r > 0.85], -1).to(device)
            opt.zero_grad(set_to_none=True)
            for part in torch.arange(batch).split(64):  # a quarter at a time: the same update with less memory
                loss = run(idx[part], None if off is None else off[part.to(device)], True)[0] * len(part) / batch
                loss.backward()
                total += loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            steady.update_parameters(model)
        steady.eval()
        if device == "mps":
            torch.mps.empty_cache()
        with torch.inference_mode():
            got = [run(i, net=steady) for i in held.split(200)]
            a = torch.cat([(g[1].softmax(-1).cpu() @ torch.tensor(ACCELS)) for g in got])
            m = torch.cat([g[2].argmax(-1).cpu() for g in got])
            true, turn = accel[held], move[held]
            hard = true < -1.5
            check = dict(loss=round(float(total) / (len(rows) // batch), 3), held_loss=round(float(sum(g[0] * len(i) for g, i in zip(got, held.split(200))) / len(held)), 3),
                         accel_error=round(float((a - true).abs().mean()), 2), brakes_when_needed=round(float((a[hard] < -1.0).float().mean()), 2),
                         brakes_for_nothing=round(float((a[true > -0.3] < -1.0).float().mean()), 3),
                         lane_moves_found=round(float((m == turn)[turn != 1].float().mean()), 2), false_moves=round(float((m != 1)[turn == 1].float().mean()), 3))
        print(f"epoch {epoch + 1}/{epochs} {time.time() - t:.0f} s", json.dumps(check), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model={k: v.cpu() for k, v in steady.module.state_dict().items()}, sensors=list(sensors), paths=paths, moments=n, check=check), out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="do", required=True)
    g = sub.add_parser("collect")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--drives", type=int, default=120)
    g.add_argument("--model", help="let this model drive; without it the planner drives")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=2)
    g = sub.add_parser("train")
    g.add_argument("data", type=Path, nargs="+")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--sensors", nargs="+", choices=SENSORS, default=list(SENSORS))
    g.add_argument("--epochs", type=int, default=12)
    g.add_argument("--start", type=Path)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--share", type=float, default=1.0, help="train on part of the data, for quick comparisons")
    g.add_argument("--no-paths", action="store_true", help="the first, coarser LiDAR view without our path drawn in")
    a = p.parse_args()
    if a.do == "collect":
        gather(a.out, a.drives, a.model, a.seed, a.workers)
    else:
        train(a.data, a.out, a.sensors, a.epochs, a.seed, a.start, paths=not a.no_paths, share=a.share)


if __name__ == "__main__":
    main()
