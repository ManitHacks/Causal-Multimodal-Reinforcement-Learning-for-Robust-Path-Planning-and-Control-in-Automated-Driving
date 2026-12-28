"""Drive every road in a split once and report how each drive ended."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import OUTCOMES, SPLITS, limit_speed, make_env


def wilson(k, n, z=1.96):
    """95% confidence interval for a success rate of k out of n."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (mid - half) / d), 3), round(min(1.0, (mid + half) / d), 3)]


def drive(job):
    """Run one driver over a list of road seeds."""
    driver, split, seeds, max_kmh, lidar_brake = job
    import torch
    torch.set_num_threads(1)
    extra = {}
    if driver == "idm":  # MetaDrive's rule-based driver; it reads the simulator's true state
        from metadrive.policy.idm_policy import IDMPolicy
        extra["agent_policy"] = IDMPolicy
    env = make_env(split, **extra)
    if driver == "idm":
        policy = lambda obs: [0.0, 0.0]  # ignored, IDMPolicy drives
    elif driver == "pure_pursuit":
        from cmdrive.pure_pursuit import act
        policy = lambda obs: act(env, obs)
    else:
        from stable_baselines3 import PPO
        model = PPO.load(driver, device="cpu")
        policy = lambda obs: model.predict(obs, deterministic=True)[0]
    if lidar_brake:
        if driver in ("idm", "pure_pursuit"):
            raise ValueError(f"{driver} already brakes for traffic")
        from cmdrive.pure_pursuit import brake_for_traffic
        unbraked = policy
        policy = lambda obs: brake_for_traffic(unbraked(obs), obs, env.agent.speed_km_h)
    if max_kmh:
        if driver == "idm":
            raise ValueError("the speed limit does not apply to idm, which ignores actions")
        free = policy
        policy = lambda obs: limit_speed(free(obs), env.agent.speed_km_h, max_kmh)
    rows = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            offsets, speeds, done = [], [], False
            while not done:
                obs, _, term, trunc, info = env.step(policy(obs))
                done = term or trunc
                v = env.agent
                offsets.append(abs(v.lane.local_coordinates(v.position)[1]))
                speeds.append(v.speed_km_h)
            rows.append(dict(
                seed=seed, steps=len(speeds), speed_kmh=float(np.mean(speeds)),
                lane_offset_m=float(np.mean(offsets)), route_completion=float(info["route_completion"]),
                **{k: bool(info[k]) for k in OUTCOMES},
            ))
    finally:
        env.close()
    return rows


def evaluate(driver, split="test", roads=100, workers=4, max_kmh=None, lidar_brake=False):
    first, count = SPLITS[split]
    seeds = list(range(first, first + min(roads, count)))
    jobs = [(driver, split, seeds[i::workers], max_kmh, lidar_brake) for i in range(workers) if seeds[i::workers]]
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        rows = sorted((r for part in pool.map(drive, jobs) for r in part), key=lambda r: r["seed"])
    n = len(rows)
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    return {
        "driver": driver, "split": split, "roads": n, "max_kmh": max_kmh, "lidar_brake": lidar_brake,
        "success": mean("arrive_dest"),
        "success_95ci": wilson(sum(r["arrive_dest"] for r in rows), n),
        "collision_free": round(1 - mean("crash"), 3),
        "out_of_road": mean("out_of_road"), "timeout": mean("max_step"),
        "route_completion": mean("route_completion"),
        "lane_offset_m": mean("lane_offset_m"), "speed_kmh": mean("speed_kmh"),
        "episodes": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("driver", help="'pure_pursuit', 'idm' or the path of a trained PPO .zip")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--roads", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-kmh", type=float, help="limit the driver's speed")
    p.add_argument("--lidar-brake", action="store_true", help="add rule-based braking to a PPO driver")
    p.add_argument("--out", type=Path, help="save results as JSON")
    a = p.parse_args()
    r = evaluate(a.driver, a.split, a.roads, a.workers, a.max_kmh, a.lidar_brake)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
