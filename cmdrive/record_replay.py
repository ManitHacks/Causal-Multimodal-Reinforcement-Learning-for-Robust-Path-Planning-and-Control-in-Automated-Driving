"""Record shortcut-test drives and save them as one HTML file you can watch in a browser."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import LIDAR_RANGE_M, LIDAR_RAYS, SPLITS
from cmdrive.shortcut import ShortcutWorld, lane_gaps, route_lanes

EVERY = 2  # keep one simulator step in two (0.2 s); the viewer fills in between
TEMPLATE = Path(__file__).with_name("replay_template.html")


def road_lines(road_map):
    """Points along the outer edge of the opposite side, the centre line, the lane divider and the right edge."""
    lines = [[], [], [], []]
    for lanes in route_lanes(road_map):
        lane, w = lanes[0], lanes[0].width
        for s in np.linspace(0, lane.length, max(2, int(lane.length / 3) + 1)):
            for line, side in zip(lines, (-2.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)):
                line.append([round(float(v), 2) for v in lane.position(s, side)])
    return lines


def record(world, model, road, aligned):
    obs, _ = world.reset(options=dict(road=road, aligned=aligned))
    env, plain_step = world.env, world.env.step
    traffic = list(env.engine.traffic_manager._traffic_vehicles)
    frames, choice = [], None

    def pose(car):
        return [round(float(car.position[0]), 2), round(float(car.position[1]), 2), round(float(car.heading_theta), 3)]

    def snap(raw):
        car, alive = env.agent, set(env.engine.traffic_manager._traffic_vehicles)
        gaps = [round(g * LIDAR_RANGE_M, 1) for g in lane_gaps(car, raw[-LIDAR_RAYS:])]
        frames.append([pose(car), round(float(car.speed_km_h), 1), choice, int(car.lane.index[-1]), gaps,
                       [pose(c) if c in alive else None for c in traffic]])

    def step(action):
        out = plain_step(action)
        if (world.steps + 1) % EVERY == 0:
            snap(out[0])
        return out

    env.step = step
    try:
        done = False
        while not done:
            choice = int(model.predict(obs, deterministic=True)[0])
            if not frames:
                snap(world.raw)
            obs, _, term, trunc, info = world.step(choice)
            done = term or trunc
    finally:
        env.step = plain_step
    return dict(night=bool(world.night), seconds=world.steps / 10, blocked_share=float(info["blocked_share"]),
                arrived=bool(info["arrive_dest"]), crashed=bool(info["crash"]), frames=frames)


def drive(job):
    name, path, split, roads = job
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model, world, out = PPO.load(path, device="cpu"), ShortcutWorld(split), {}
    try:
        for road in roads:
            pair = [record(world, model, road, aligned) for aligned in (True, False)]
            out[road] = dict(blocked=world.blocked, lines=road_lines(world.env.current_map), pair=pair)
    finally:
        world.close()
    return name, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortcut", default="models/phase2_shortcut_s0.zip")
    p.add_argument("--control", default="models/phase2_control_s0.zip")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--roads", type=int, default=12, help="record the first N roads of the split")
    p.add_argument("--out", type=Path, default=Path("results/replay.html"))
    a = p.parse_args()
    first, count = SPLITS[a.split]
    roads = list(range(first, first + min(a.roads, count)))
    jobs = [("shortcut", a.shortcut, a.split, roads), ("control", a.control, a.split, roads)]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        drives = dict(pool.map(drive, jobs))
    data = dict(
        dt=EVERY / 10, lidar=LIDAR_RANGE_M,
        roads={r: dict(blocked=d["blocked"], lines=d["lines"]) for r, d in drives["shortcut"].items()},
        drives={name: {r: d["pair"] for r, d in by_road.items()} for name, by_road in drives.items()},
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"{len(roads)} roads, {a.out.stat().st_size / 1e6:.1f} MB: {a.out}")


if __name__ == "__main__":
    main()
