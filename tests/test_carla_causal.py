"""The lighting test for CARLA, run in a tiny stand-in for it. This checks our code, not CARLA itself."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENV = os.environ | {"PYTHONPATH": f"{ROOT / 'tests' / 'stand_in_road'}:{ROOT}"}


def run(*words):
    done = subprocess.run([sys.executable, "-m", "cmdrive.carla_causal", *map(str, words)], env=ENV, cwd=ROOT, capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
    return done.stdout


def test_records_twins_and_drives_the_stand_in_road(tmp_path):
    run("roads", "--out", tmp_path, "--towns", "Town04")  # one town: split it
    spots = json.loads((tmp_path / "roads.json").read_text())
    assert len(spots["test"]) == 20 and len(spots["train"]) > 20
    test, train = (np.array([q[3] for q in spots[k]]) for k in ("test", "train"))
    assert np.abs(test[:, None] - train[None]).min() > 390  # no shared ground
    run("roads", "--out", tmp_path)
    spots = json.loads((tmp_path / "roads.json").read_text())
    assert spots["train_town"] == "Town04" != spots["test_town"] and len(spots["test"]) >= 20 and len(spots["train"]) == 150

    place, tries = spots["test"][1][3] + 100, 0  # CARLA crashes whenever our car passes here
    screen = [sys.executable, "-m", "cmdrive.carla_causal", "screen", "--out", tmp_path, "--roads", "4"]
    while (done := subprocess.run(screen + ["--resume"] * (tries > 0), env=ENV | {"CRASH_AT": str(place)}, cwd=ROOT, capture_output=True, text=True, timeout=200)).returncode:
        tries += 1
        assert done.returncode == 75 and tries < 6, done.stdout + done.stderr
    kept = json.loads((tmp_path / "roads.json").read_text())
    assert tries >= 1 and len(kept["test"]) == 4 and kept["pool"] == spots["test"] and kept["test"][0] == spots["test"][0]
    assert all(not q[3] + 5 < place < q[3] + 330 for q in kept["test"]) and not (tmp_path / "crashes.json").exists()
    rows = json.loads((tmp_path / "test_scripted.json").read_text())["episodes"]
    assert len(rows) == 8 and all(r["arrive_dest"] for r in rows)

    seen = run("lights", "--out", tmp_path, "--settle", 1)
    assert seen.count("the cars change") == 8 and "change 0 pixels by over 25" not in seen

    froze = subprocess.run([sys.executable, "-m", "cmdrive.carla_causal", "record", "--out", tmp_path, "--drives", "12"], env=ENV | {"FREEZE_AFTER": "6700"},
                           cwd=ROOT, capture_output=True, text=True, timeout=200)
    assert froze.returncode == 75 and "stopped answering" in froze.stdout, froze.stdout + froze.stderr
    got = run("record", "--out", tmp_path, "--drives", 12, "--resume")  # a new server goes on where the frozen one stopped
    assert "going on after 9 drives" in got
    whole = [np.load(tmp_path / "drives" / f"{n}.npy") for n in ("done", "action", "reward")]
    run("record", "--out", tmp_path, "--drives", 12)
    assert whole[0].sum() == 12 and all(np.array_equal(x, np.load(tmp_path / "drives" / f"{n}.npy")) for x, n in zip(whole, ("done", "action", "reward")))

    run("record", "--out", tmp_path, "--drives", 4)
    d = {f.stem: np.load(f) for f in (tmp_path / "drives").glob("*.npy")}
    n = len(d["action"])
    assert d["done"].sum() == 4 and n > 30 and d["day"].shape == (n, 54, 96, 3)
    assert d["day"].mean() > 150 > 80 > d["night"].mean()  # the light differs...
    red = lambda x: x[..., 0].astype(int) - x[..., 1] > 40
    assert (red(d["day"]).sum((1, 2)) > 0).mean() > 0.3
    assert np.abs(red(d["day"]).astype(int) - red(d["night"])).mean() < 0.01  # ...and the cars are in the same place
    blind = (d["lidar"][..., 2] == 0).all((1, 2))
    assert 0.2 < blind.mean() < 0.95
    assert 15 < np.median(d["reward"]) < 27  # MetaDrive gives about 26 for 3 s at full speed

    run("test", "models/camera_causal_s0.pt", "--out", tmp_path, "--roads", 1, "--lidar-dropout", 0)
    rows = json.loads((tmp_path / "test_camera_causal_s0.json").read_text())["episodes"]
    assert [r["aligned"] for r in rows] == [True, False] and all(r["metres"] > 100 for r in rows)
    near = [(c["next_car"], c["lidar_sees"]) for r in rows for c in r["choices"] if 10 < c["next_car"] < 45]
    assert len(near) > 3 and all(abs(a - 2.4 - b) < 2 for a, b in near)  # LiDAR agrees with where the cars are


def test_two_lane_traffic_can_be_passed(tmp_path):
    run("roads", "--out", tmp_path)
    run("test", "rule", "--out", tmp_path, "--roads", 3, "--lidar-dropout", 0, "--no-camera", "--traffic", "both")
    rows = json.loads((tmp_path / "test_rule.json").read_text())["episodes"]
    assert len(rows) == 6 and all(r["arrive_dest"] and r["passed"] >= 3 and r["blocked_lane"] is None for r in rows)
    for r in rows:  # cars in both lanes, and the way through changes sides
        assert min(c["next_left"] for c in r["choices"]) < 60 > min(c["next_right"] for c in r["choices"])
        assert len({c["choice"] for c in r["choices"]}) == 2


def test_mirrored_moments_swap_the_lanes():
    import torch
    from cmdrive.lane_choice import mirrored
    rng = torch.Generator().manual_seed(0)
    lanes = torch.rand(2, 3, 6, 12, generator=rng)
    x = torch.rand(2, 54, 96, 3, generator=rng), torch.rand(2, 3, 240, 3, generator=rng), lanes.flatten(1, 2), torch.rand(2, 8, generator=rng)
    y = mirrored(*x)
    assert all(torch.equal(a, b) for a, b in zip(x, mirrored(*y)))
    assert torch.equal(y[0][:, :, 0], x[0][:, :, -1]) and torch.equal(y[1][..., 1], -x[1][..., 1]) and torch.equal(y[1][..., 2], x[1][..., 2])
    swapped = y[2].unflatten(1, (3, 6))
    assert torch.equal(swapped[:, 0, :, 0], lanes[:, 2, :, 0]) and torch.equal(swapped[:, 0, :, 1], -lanes[:, 2, :, 1]) and torch.equal(swapped[:, 0, :, 8:], lanes[:, 2, :, 8:])
    assert torch.equal(y[3][:, 5], x[3][:, 6]) and torch.equal(y[3][:, 1:3], -x[3][:, 1:3])
