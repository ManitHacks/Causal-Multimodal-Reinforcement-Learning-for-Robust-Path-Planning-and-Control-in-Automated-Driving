"""Drive unseen roads with cars in both lanes and count crashes, overtakes and lane changes."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import SPLITS
from cmdrive.evaluate import wilson
from cmdrive.shortcut import ShortcutWorld


RULES = ("stay", "more_room", "careful")


class Tally:
    """Counts overtakes (a slow car goes from ahead to behind) and actual lane changes during one drive."""

    def __init__(self, world):
        self.env = world.env
        self.cars = list(self.env.engine.traffic_manager._traffic_vehicles)
        self.lane, self.ahead, self.passed, self.changes = None, set(), 0, 0
        self.crash = None

    def update(self):
        me = self.env.agent
        for i, car in enumerate(self.cars):
            dx, dy = car.position[0] - me.position[0], car.position[1] - me.position[1]
            along = dx * math.cos(me.heading_theta) + dy * math.sin(me.heading_theta)
            if math.hypot(dx, dy) < 15:
                if along > 0:
                    self.ahead.add(i)
                elif i in self.ahead:
                    self.ahead.remove(i)
                    self.passed += 1
        lane = me.lane.index[-1]
        self.changes += self.lane is not None and lane != self.lane
        self.lane = lane
        if me.crash_vehicle and self.crash is None:
            self.crash = self.describe_crash(me)

    def describe_crash(self, me):
        """Where the closest car was, in our car's frame: metres ahead and to the left, and both speeds."""
        c, s = math.cos(me.heading_theta), math.sin(me.heading_theta)
        gaps = [(car.position[0] - me.position[0], car.position[1] - me.position[1], car) for car in self.cars]
        dx, dy, car = min(gaps, key=lambda g: math.hypot(g[0], g[1]))
        return dict(ahead=round(float(dx * c + dy * s), 1), left=round(float(dy * c - dx * s), 1),
                    our_kmh=round(float(me.speed_km_h)), their_kmh=round(float(car.speed_km_h)),
                    our_angle=round(self.angle(me)), their_angle=round(self.angle(car)))

    @staticmethod
    def angle(car):
        """Degrees between the car and its lane; more than a few means it is changing lane."""
        along = car.lane.local_coordinates(car.position)[0]
        return math.degrees(math.remainder(car.heading_theta - car.lane.heading_theta_at(along), 2 * math.pi))

    def traffic_changes(self):
        return sum(getattr(self.env.engine.get_policy(car.id), "changes", 0) for car in self.cars)


def careful(obs):
    """Take the lane that lets us drive faster, but only if nobody is beside us there or closing in from behind."""
    lane = round(float(obs[3]))
    speed = obs[4] * 30 / 3.6
    side = [obs[5:9], obs[9:13]]

    def pace(lane):  # average speed over the next 6 s before we would sit behind the car ahead
        gap, v = side[lane][0] * 50, side[lane][1] * 30 / 3.6
        return min(30 / 3.6, max(0, gap - 10) / 6 + v)

    ahead, v_ahead, behind, v_behind = side[1 - lane]
    clear = (ahead * 50 - max(0, speed - v_ahead * 30 / 3.6) * 1.5 > 7
             and behind * 50 - max(0, v_behind * 30 / 3.6 - speed) * 3 > 7)
    return 1 - lane if clear and pace(1 - lane) > pace(lane) + 0.5 else lane


def view_for(model):
    """The view a rule or trained policy needs."""
    if isinstance(model, str):
        return "wide" if model == "careful" else "gaps"
    return "wide" if model.observation_space.shape == (13,) else "gaps"


def choose(model, obs):
    """A trained policy, or a simple rule: 'stay' never changes lane, 'more_room' takes the lane with more room."""
    if model == "stay":
        return round(float(obs[3]))
    if model == "more_room":
        return round(float(obs[3])) if abs(obs[1] - obs[2]) < 0.1 else int(obs[2] > obs[1])
    if model == "careful":
        return careful(obs)
    return int(model.predict(obs, deterministic=True)[0])


def drive(job):
    path, split, roads, traffic = job
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = path if path in RULES else PPO.load(path, device="cpu")
    view = view_for(model)
    world, rows = ShortcutWorld(split, correlation=0.5, traffic=traffic, view=view), []
    plain_step = world.env.step
    try:
        for road in roads:
            obs, _ = world.reset(seed=road, options=dict(road=road))
            tally, done = Tally(world), False

            def step(action):
                out = plain_step(action)
                tally.update()
                return out

            world.env.step = step
            while not done:
                obs, _, term, trunc, info = world.step(choose(model, obs))
                done = term or trunc
            rows.append(dict(road=road, night=bool(world.night), seconds=world.steps / 10, passed=tally.passed,
                             lane_changes=int(tally.changes), arrived=bool(info["arrive_dest"]),
                             crash=bool(info["crash"]), out_of_road=bool(info["out_of_road"]), timeout=bool(info["max_step"]),
                             traffic_changes=tally.traffic_changes(), crash_details=tally.crash))
    finally:
        world.close()
    return rows


def interval(rows, key):
    """95% range for a rate. Repeats of one road are not independent, so with repeats it resamples whole roads."""
    roads = {}
    for row in rows:
        roads.setdefault(row["road"], []).append(row[key])
    means = np.array([np.mean(v) for v in roads.values()])
    if len(roads) == len(rows):
        return wilson(int(means.sum()), len(means))
    picks = np.random.default_rng(0).integers(len(means), size=(10000, len(means)))
    return [round(float(v), 3) for v in np.percentile(means[picks].mean(1), (2.5, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="path of a trained .zip, 'stay' (never changes lane), 'more_room' (takes the emptier lane) "
                   "or 'careful' (takes the faster lane when it is safe, using the wide view)")
    p.add_argument("--traffic", choices=("busy", "weaving"), default="busy")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--roads", type=int, default=100)
    p.add_argument("--repeats", type=int, default=1, help="drive every road this often, in shuffled orders; "
                   "weaving traffic magnifies tiny simulator drift, so single drives do not repeat exactly")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, help="save results as JSON")
    a = p.parse_args()
    first, count = SPLITS[a.split]
    ids = list(range(first, first + min(a.roads, count)))
    orders = [ids] + [np.random.default_rng(k).permutation(ids).tolist() for k in range(1, a.repeats)]
    jobs = [(a.model, a.split, part, a.traffic) for ids_ in orders for i in range(a.workers) if (part := ids_[i::a.workers])]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = sorted((r for part in pool.map(drive, jobs) for r in part), key=lambda r: r["road"])
    n = len(rows)
    total = {k: sum(r[k] for r in rows) for k in
             ("arrived", "crash", "out_of_road", "timeout", "passed", "lane_changes", "traffic_changes")}
    result = dict(model=a.model, traffic=a.traffic, split=a.split, roads=len(ids), drives=n, **total,
                  seconds=round(sum(r["seconds"] for r in rows) / n, 1),
                  arrived_95ci=interval(rows, "arrived"), crash_95ci=interval(rows, "crash"))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result | dict(episodes=rows), indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
