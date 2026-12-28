"""Rebuild results/FUSION_RESULTS.md from the saved drives."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent / "results"
NAMES = {"light": "Light traffic", "heavy": "Heavy traffic", "flow": "Constantly flowing",
         "accidents": "Broken-down cars, cones", "two_lanes": "Two-lane roads", "long": "Long routes"}


def load(name):
    d = json.loads((R / f"{name}.json").read_text())
    if isinstance(d, dict):
        d = next(d[k] for k in ("episodes", "runs", "drives") if k in d)
    return {(e["scenario"], e["seed"]): e for e in d}


def end(e):
    return "arrived" if e["arrive_dest"] else "crash" if e["crash"] else "road" if e["out_of_road"] else "stuck"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * (p * (1 - p) / n + z * z / 4 / n / n) ** 0.5 / d
    return f"{m - h:.0%}-{m + h:.0%}"


def row(label, d, keys):
    c, n = Counter(end(d[k]) for k in keys), len(keys)
    m = {q: np.mean([d[k][q] for k in keys]) for q in ("speed_kmh", "lane_offset_m")}
    return (f"| {label} | {c['arrived']} of {n}, {c['arrived'] / n:.0%} ({wilson(c['arrived'], n)}) | {c['crash']} ({c['crash'] / n:.0%}) "
            f"| {c['road']} | {c['stuck']} ({c['stuck'] / n:.0%}) | {m['speed_kmh']:.0f} km/h | {m['lane_offset_m']:.2f} m |")


def gap(a, b, keys, what):
    """Difference in points with a 95% range; whole roads are resampled, since six drives share each road."""
    roads = sorted({k[1] for k in keys})
    x = np.array([np.mean([(end(a[k]) == what) - (end(b[k]) == what) for k in keys if k[1] == r]) for r in roads]) * 100
    m = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return f"{x.mean():+.0f} ({lo:+.0f} to {hi:+.0f})"


def main():
    f, cam, lid = load("fusion_test"), load("fusion_test_camera_only"), load("fusion_test_lidar_only")
    off_c, off_l = load("fusion_test_camera_off"), load("fusion_test_lidar_off")
    plan, ppo, noisy, pursuit = (load(f"city_{x}_test") for x in ("planner", "ppo_planner", "ppo_planner_noise", "pure_pursuit"))
    keys, few = list(f), list(off_c)
    assert all(set(d) == set(keys) for d in (cam, lid, plan, ppo, noisy, pursuit)) and set(off_l) == set(few)
    head = ["| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre |", "|---|---|---|---|---|---|---|"]
    out = ["# Camera, LiDAR and map fusion: results on unseen roads", "",
           "Limit 30 km/h. Test roads 50-99 in six kinds of traffic, 300 drives per driver, the same drives as `CITY_RESULTS.md`. "
           "The fusion model was fixed before it drove any of them. One training seed per model.", "",
           "## Every driver on the same 300 drives", "", *head,
           row("**Fusion: camera + LiDAR + map**", f, keys), row("LiDAR + map only", lid, keys), row("Camera + map only", cam, keys),
           row("Planner, the teacher (exact car positions)", plan, keys), row("PPO decisions + planner (exact car positions)", ppo, keys),
           row("The same, imperfect sensing", noisy, keys), row("Pure pursuit", pursuit, keys), "",
           "## Fusion minus the others, in percentage points (95% range)", "",
           "| Compared with | Arrived | Crashed |", "|---|---|---|"]
    for label, d in (("LiDAR + map only", lid), ("Camera + map only", cam), ("Planner", plan), ("PPO decisions + planner", ppo), ("Pure pursuit", pursuit)):
        out.append(f"| {label} | {gap(f, d, keys, 'arrived')} | {gap(f, d, keys, 'crash')} |")
    out += ["", "A range that includes 0 means the gap could be chance.", "",
            "## One sensor switched off in the fusion model", "", "Same model, no retraining, roads 50-69 only (120 drives).", "", *head,
            row("Both sensors", f, few), row("Camera off", off_c, few), row("LiDAR off", off_l, few), "",
            "## By traffic: arrived / crashed, out of 50", "",
            "| Traffic | Fusion | LiDAR + map | Camera + map | Planner |", "|---|---|---|---|---|"]
    for s, label in NAMES.items():
        c = [Counter(end(d[k]) for k in keys if k[0] == s) for d in (f, lid, cam, plan)]
        out.append(f"| {label} | " + " | ".join(f"{x['arrived']} / {x['crash']}" for x in c) + " |")
    out += ["", "## How it crashed", "", "| Driver | Crashes | Our car was waiting | Most common kinds |", "|---|---|---|---|"]
    for label, d in (("Fusion", f), ("LiDAR + map only", lid), ("Camera + map only", cam), ("Planner", plan)):
        x = [e.get("crash_details") or {} for e in d.values() if end(e) == "crash"]
        kinds = Counter(i.get("kind", "not recorded") for i in x).most_common(3)
        wait = sum(bool(i.get("waiting")) for i in x) if any("waiting" in i for i in x) else "not recorded"
        out.append(f"| {label} | {len(x)} | {wait} | {', '.join(f'{k} {n}' for k, n in kinds)} |")
    (R / "FUSION_RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
