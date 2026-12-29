"""Rebuild results/CAMERA_CAUSAL_RESULTS.md from the saved drives."""
import json

import numpy as np

from causal_tables import R, compare, load, spread

DRIVERS = {  # label: file name, "{s}" is the training seed
    "**Causal, camera + LiDAR**": "camera_causal_s{s}_test",
    "Plain, camera + LiDAR": "camera_plain_s{s}_test",
    "Usual fixes: even out and vary brightness": "camera_usual_fixes_s{s}_test",
    "Trained with random light": "camera_random_light_s{s}_test",
    "LiDAR only, plain": "camera_lidar_only_s{s}_test",
    "Causal, camera only": "camera_causal_camera_only_s{s}_test",
    "No camera or LiDAR (sanity check)": "camera_no_sensors_s{s}_test",
}

LOST = {"**Causal, camera + LiDAR**": "causal", "Trained with random light": "random_light", "LiDAR only, plain": "lidar_only"}


def main():
    out = ["# Causal learning from camera and LiDAR: results on unseen roads", "",
           "100 unseen roads, each driven in normal and in flipped light with everything else the same. Three training seeds per driver "
           "(300 drives per light). The light changes the camera picture; no input holds the light alone. LiDAR gives no points on half of the "
           "decisions. All drivers learned from the same recorded drives, and except for the one with random light only saw pictures where the "
           "lighting matched the blocked lane. The causal drivers were also given the same moments in the other light, without being told what to do there. "
           "Own speed is hidden from every driver, because it gives the slow lane away; the first version showed it, see camera_first_version/.", ""]
    out += compare(DRIVERS, "Causal, camera + LiDAR")
    rng = np.random.default_rng(1)
    lost = {k: load(f"camera_{f}_s{{s}}_nolidar") for k, f in LOST.items()}
    out += ["", "## LiDAR lost for the whole drive", "", "The same models and roads, with no LiDAR points for any lane choice (the brakes keep theirs). "
            "Nothing was retrained for it.", "",
            "| Driver | Arrived, normal | Arrived, flipped | Each seed, flipped | Crashed, flipped | Blocked lane, flipped |", "|---|---|---|---|---|---|"]
    for k, (a, b, c) in lost.items():
        out.append(f"| {k} | {a[..., 0].mean():.1%} | {a[..., 1].mean():.1%} | {', '.join(f'{x:.0%}' for x in a[..., 1].mean(1))} | {c[..., 1].mean():.1%} | {b[..., 1].mean():.0%} |")
    first, *others = lost
    for k in others:
        d = (lost[first][0][..., 1] - lost[k][0][..., 1]) * 100
        lo, hi = spread(d, rng)
        out += ["", f"{first.strip('*')} minus {k}, arrived in flipped light: {d.mean():+.1f} points (95% range {lo:+.1f} to {hi:+.1f})."]
    text = dict(nothing="Nothing (simulator noise)", light="Lighting", slow_lane="Lane with slow cars")
    f = json.loads((R / "camera_discovery.json").read_text())
    out += ["", "## Discovery: what changes the picture, and what changes the outcome", "", "The same driving plan twice with one thing changed, on training roads.", "",
            "| Changed | Camera, average change per pixel (0-255) | LiDAR rays that change | Average change in reward | Arrived or not changed |", "|---|---|---|---|---|"]
    for k, v in f["table"].items():
        out.append(f"| {text[k]} | {v['picture_change']:.1f} | {v['lidar_change']:.1%} | {v['reward_change']:.2f} | {v['outcomes_changed']} of {v['drives']} |")
    (R / "CAMERA_CAUSAL_RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
