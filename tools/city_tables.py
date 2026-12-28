"""Turn results/city_*_test.json into one results table, results/CITY_RESULTS.md."""
import json
from math import comb
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
NAMES = {"city_ppo_planner_test": "PPO decisions + planner", "city_ppo_planner_noise_test": "The same, imperfect sensing", "city_planner_test": "Planner", "city_pure_pursuit_test": "Pure pursuit",
         "city_ppo_lidar_run4_braking_test": "PPO steering + braking (old best)"}
KINDS = {"light": "Light traffic", "heavy": "Heavy traffic", "flow": "Constantly flowing", "accidents": "Broken-down cars, cones",
         "two_lanes": "Two-lane roads", "long": "Long routes", "all": "**All six**"}
runs = {n: json.loads((RES / f"{f}.json").read_text()) for f, n in NAMES.items() if (RES / f"{f}.json").exists()}
pct = lambda x: f"{100 * x:.0f}%"
key = lambda r: (r["scenario"], r["seed"])
out = ["# City driving: results on unseen roads", "",
       "Limit 30 km/h. Test roads 50-99 in each of six scenarios, each driven once: 300 drives per driver. "
       "Nothing in the planner work used these roads. An earlier version was scored on roads 0-49; see `city_first_version/`.", "",
       "Imperfect sensing: other cars are seen 0.2 s late, 5% are missed at each step, with errors of about 0.15 m, 2 degrees and 0.3 m/s.", "", "## Reached the destination", "",
       "| Scenario | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
for k, label in KINDS.items():
    out.append(f"| {label} | " + " | ".join(pct(r["summary"][k]["success"]) for r in runs.values()) + " |")
out += ["", "## Crashed", "", "| Scenario | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
for k, label in KINDS.items():
    out.append(f"| {label} | " + " | ".join(pct(r["summary"][k]["crash"]) for r in runs.values()) + " |")
out += ["", "## Everything together", "",
        "| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre | Jerk (m/s³) | Hard brakes per drive |",
        "|---|---|---|---|---|---|---|---|---|"]
for n, r in runs.items():
    s = r["summary"]["all"]
    out.append(f"| {n} | {pct(s['success'])} ({pct(s['success_95ci'][0])}–{pct(s['success_95ci'][1])}) | {pct(s['crash'])} | {pct(s['out_of_road'])} | "
               f"{pct(s['jam'] + s['timeout'])} | {s['speed_kmh']:.0f} km/h | {s['lane_offset_m']:.2f} m | {s['jerk']:.1f} | {s['hard_brakes']:.1f} |")
out += ["", "## Is the difference more than luck?", "",
        "The same roads for both drivers, counting only roads where one crashed and the other did not.", "",
        "| Compared | Only the first crashed | Only the second crashed | Chance of a gap this big by luck |", "|---|---|---|---|"]
names = list(runs)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        A, B = ({key(r): r["crash"] for r in runs[x]["episodes"]} for x in (a, b))
        x, y = sum(A[q] and not B[q] for q in A if q in B), sum(B[q] and not A[q] for q in A if q in B)
        p = min(1, 2 * sum(comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1
        out.append(f"| {a} / {b} | {x} | {y} | {'under 0.1%' if p < 0.001 else f'{100 * p:.1f}%'} |")
first = next(iter(n for n in ("PPO decisions + planner", "Planner") if n in runs))
for n in (x for x in ("PPO decisions + planner", "Planner") if x in runs):
    C = [r["crash_details"] for r in runs[n]["episodes"] if r["crash"]]
    kinds = {}
    for c in C:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    out += ["", f"**{n}, its {len(C)} crashes:** " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])) +
            f". In {sum(bool(c.get('waiting')) for c in C)} of them our car was standing still when it was hit."]
(RES / "CITY_RESULTS.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
