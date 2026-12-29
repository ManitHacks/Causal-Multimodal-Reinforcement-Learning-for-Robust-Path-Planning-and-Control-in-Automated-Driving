"""Rebuild results/CAUSAL_RESULTS.md from the saved drives."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent / "results"
SEEDS = (0, 1, 2)
DRIVERS = {  # label: file name, "{s}" is the training seed
    "**Causal PPO** (penalty + adjustment)": "phase4_causal_s{s}_test",
    "Plain PPO, learned the shortcut": "phase4_shortcut_s{s}_test",
    "Light hidden by hand": "phase4_hidden_s{s}_test",
    "Trained with random light (control)": "phase4_control_s{s}_test",
    "Penalty only": "phase4_penalty_only_s{s}_test",
    "Adjustment only, no retraining": "phase4_adjust_only_s{s}_test",
}


def load(name):
    """Arrived or not, and share of time in the blocked lane: (seeds, roads, normal or flipped)."""
    rows = [json.loads((R / f"{name.format(s=s)}.json").read_text())["episodes"] for s in SEEDS]
    pick = lambda key: np.array([[[float(r[key]) for r in e if r["aligned"] == a] for a in (True, False)] for e in rows]).transpose(0, 2, 1)
    return pick("arrive_dest"), pick("blocked_share"), pick("crash")


def spread(x, rng):
    """95% range of a mean over (seeds, roads), drawing both training seeds and roads again."""
    n, m = x.shape
    out = [x[np.ix_(rng.integers(n, size=n), rng.integers(m, size=m))].mean() for _ in range(5000)]
    return np.percentile(out, [2.5, 97.5])


def compare(drivers, first):
    """The tables that set the first driver against the others."""
    rng, data = np.random.default_rng(0), {k: load(f) for k, f in drivers.items()}
    out = ["## Arrived", "",
           "| Driver | Normal light | Flipped light | Each seed, flipped | Lost when flipped (95% range) |", "|---|---|---|---|---|"]
    for k, (a, _, _) in data.items():
        lo, hi = spread((a[..., 0] - a[..., 1]) * 100, rng)
        lost = (a[..., 0] - a[..., 1]).mean() * 100
        out.append(f"| {k} | {a[..., 0].mean():.1%} | {a[..., 1].mean():.1%} | {', '.join(f'{x:.0%}' for x in a[..., 1].mean(1))} | {round(lost) + 0} points ({lo:.0f} to {hi:.0f}) |")
    out += ["", f"## {first} minus the others, flipped light", "", "| Compared with | Arrived, points (95% range) |", "|---|---|"]
    names = list(data)
    for k in names[1:]:
        d = (data[names[0]][0][..., 1] - data[k][0][..., 1]) * 100
        lo, hi = spread(d, rng)
        out.append(f"| {k} | {d.mean():+.1f} ({lo:+.1f} to {hi:+.1f}) |")
    out += ["", "The ranges draw both roads and training seeds again. With three seeds they are rough.", "", "## Time in the blocked lane and crashes", "",
            "| Driver | Blocked lane, normal | Flipped | Crashed, normal | Flipped |", "|---|---|---|---|---|"]
    for k, (_, b, c) in data.items():
        out.append(f"| {k} | {b[..., 0].mean():.0%} | {b[..., 1].mean():.0%} | {c[..., 0].mean():.1%} | {c[..., 1].mean():.1%} |")
    return out


def main():
    out = ["# Causal PPO: results on unseen roads", "",
           "100 unseen roads, each driven in normal and in flipped light with everything else the same. Three training seeds per driver "
           "(300 drives per light). LiDAR gives no lane gaps on half of the decisions. Every driver except the control trained only where the "
           "lighting always matched the blocked lane.", ""] + compare(DRIVERS, "Causal PPO")
    f = json.loads((R / "causal_discovery.json").read_text())
    text = dict(repeat="Nothing (simulator noise)", light="Lighting", lidar="LiDAR lost", slow_lane="Lane with slow cars", first_choice="Our first lane choice")
    out += ["", "## Discovery: what causes the outcome", "", f"{len(f['roads'])} training roads, 4 fixed driving plans each. One thing is changed at a time.", "",
            "| Changed | Average change in reward | Arrived or not changed | Inputs it moves | A cause? |", "|---|---|---|---|---|"]
    for k, v in f["factors"].items():
        out.append(f"| {text[k]} | {v['reward_change']:.2f} | {v['outcomes_changed']} of {v['drives']} | {', '.join(v['moves']) or 'none'} | {'-' if k == 'repeat' else 'yes' if v['is_cause'] else 'no'} |")
    out += ["", f"Inputs moved only by things that cause nothing: **{', '.join(f['false_inputs'])}**. A full drive earns about 300 reward."]
    (R / "CAUSAL_RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
