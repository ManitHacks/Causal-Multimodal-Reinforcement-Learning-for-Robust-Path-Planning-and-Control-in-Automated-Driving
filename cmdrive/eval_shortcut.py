"""Drive the same unseen roads with normal and flipped lighting, changing nothing else."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import OUTCOMES, SPLITS
from cmdrive.evaluate import wilson
from cmdrive.shortcut import LEFT, RIGHT, ShortcutWorld


RULES = ("lidar", "light", "light_when_blind")


def choose(model, obs):
    """A trained policy, or a scripted driver that shows what following each clue leads to."""
    if model not in RULES:
        return int(model.predict(obs, deterministic=True)[0])
    by_light = RIGHT if obs[0] < 0.5 else LEFT  # in training, night meant the left lane was blocked
    if model == "light":
        return by_light
    if abs(obs[1] - obs[2]) > 0.1:
        return RIGHT if obs[2] > obs[1] else LEFT
    return by_light if model == "light_when_blind" else round(float(obs[3]))


def load(name):
    """model.zip; model.zip:raw drives without the causal adjustment; model.zip:adjust adds it to any PPO model."""
    from cmdrive.causal import CausalPPO
    file, _, how = name.partition(":")
    model = CausalPPO.load(file, device="cpu")
    if how == "raw":
        model.usual = None
    elif how == "adjust":
        # the lighting of the training world: nights at 0.05-0.35 and days at 0.65-0.95, equally often
        dark = np.linspace(0.05, 0.35, 16)
        model.false_inputs, model.usual = (0,), np.concatenate([dark, 1 - dark])[:, None].astype(np.float32)
    return model


def drive(job):
    model_path, split, roads, dropout, hide_light = job
    import torch
    torch.set_num_threads(1)
    model = model_path if model_path in RULES else load(model_path)
    world = ShortcutWorld(split, lidar_dropout=dropout, hide_light=hide_light)
    rows = []
    try:
        for road in roads:
            for aligned in (True, False):
                obs, _ = world.reset(options=dict(road=road, aligned=aligned))
                done = False
                while not done:
                    obs, _, term, trunc, info = world.step(choose(model, obs))
                    done = term or trunc
                rows.append(dict(
                    road=road, aligned=aligned, blocked_lane=world.blocked, seconds=world.steps / 10,
                    blocked_share=float(info["blocked_share"]), **{k: bool(info[k]) for k in OUTCOMES},
                ))
    finally:
        world.close()
    return rows


def summarise(rows):
    n, wins = len(rows), sum(r["arrive_dest"] for r in rows)
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    return {
        "roads": n, "success": wins / n, "success_95ci": wilson(wins, n), "crash": mean("crash"),
        "out_of_road": mean("out_of_road"), "timeout": mean("max_step"), "seconds": mean("seconds"), "blocked_share": mean("blocked_share"),
    }


def evaluate(model_path, split="test", roads=100, workers=4, dropout=0.0, hide_light=False):
    first, count = SPLITS[split]
    ids = list(range(first, first + min(roads, count)))
    jobs = [(str(model_path), split, ids[i::workers], dropout, hide_light) for i in range(workers) if ids[i::workers]]
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        rows = sorted((r for part in pool.map(drive, jobs) for r in part), key=lambda r: (r["road"], not r["aligned"]))
    normal, flipped = rows[::2], rows[1::2]
    return {
        "model": str(model_path), "split": split, "lidar_dropout": dropout,
        "normal": summarise(normal), "flipped": summarise(flipped),
        "won_only_normal": sum(a["arrive_dest"] and not b["arrive_dest"] for a, b in zip(normal, flipped)),
        "won_only_flipped": sum(b["arrive_dest"] and not a["arrive_dest"] for a, b in zip(normal, flipped)),
        "episodes": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="path of a trained .zip, or a scripted driver: " + ", ".join(RULES))
    p.add_argument("--lidar-dropout", type=float, default=0.0, help="share of decisions without LiDAR gaps")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--roads", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, help="save results as JSON")
    p.add_argument("--hide-light", action="store_true", help="for a policy trained with --hide-light")
    a = p.parse_args()
    r = evaluate(a.model, a.split, a.roads, a.workers, a.lidar_dropout, a.hide_light)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
