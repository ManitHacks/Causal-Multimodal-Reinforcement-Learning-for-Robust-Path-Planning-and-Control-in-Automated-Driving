# Causal learning from camera and LiDAR: results on unseen roads

100 unseen roads, each driven in normal and in flipped light with everything else the same. Three training seeds per driver (300 drives per light). The light changes the camera picture; no input holds the light alone. LiDAR gives no points on half of the decisions. All drivers learned from the same recorded drives, and except for the one with random light only saw pictures where the lighting matched the blocked lane. The causal drivers were also given the same moments in the other light, without being told what to do there. Own speed is hidden from every driver, because it gives the slow lane away; the first version showed it, see camera_first_version/.

## Arrived

| Driver | Normal light | Flipped light | Each seed, flipped | Lost when flipped (95% range) |
|---|---|---|---|---|
| **Causal, camera + LiDAR** | 100.0% | 99.3% | 100%, 99%, 99% | 1 points (0 to 2) |
| Plain, camera + LiDAR | 100.0% | 21.3% | 13%, 27%, 24% | 79 points (69 to 88) |
| Usual fixes: even out and vary brightness | 99.7% | 15.7% | 15%, 20%, 12% | 84 points (76 to 91) |
| Trained with random light | 99.3% | 97.7% | 99%, 97%, 97% | 2 points (-1 to 5) |
| LiDAR only, plain | 90.3% | 90.3% | 89%, 89%, 93% | 0 points (0 to 0) |
| Causal, camera only | 100.0% | 99.3% | 100%, 99%, 99% | 1 points (0 to 2) |
| No camera or LiDAR (sanity check) | 63.0% | 63.0% | 65%, 61%, 63% | 0 points (0 to 0) |

## Causal, camera + LiDAR minus the others, flipped light

| Compared with | Arrived, points (95% range) |
|---|---|
| Plain, camera + LiDAR | +78.0 (+68.0 to +87.7) |
| Usual fixes: even out and vary brightness | +83.7 (+75.7 to +90.7) |
| Trained with random light | +1.7 (-0.7 to +4.7) |
| LiDAR only, plain | +9.0 (+4.3 to +15.0) |
| Causal, camera only | +0.0 (-2.0 to +2.0) |
| No camera or LiDAR (sanity check) | +36.3 (+27.7 to +45.7) |

The ranges draw both roads and training seeds again. With three seeds they are rough.

## Time in the blocked lane and crashes

| Driver | Blocked lane, normal | Flipped | Crashed, normal | Flipped |
|---|---|---|---|---|
| **Causal, camera + LiDAR** | 22% | 23% | 0.0% | 0.3% |
| Plain, camera + LiDAR | 29% | 84% | 0.0% | 8.0% |
| Usual fixes: even out and vary brightness | 29% | 84% | 0.3% | 7.3% |
| Trained with random light | 32% | 32% | 0.7% | 2.0% |
| LiDAR only, plain | 39% | 39% | 5.7% | 5.7% |
| Causal, camera only | 23% | 25% | 0.0% | 0.3% |
| No camera or LiDAR (sanity check) | 52% | 52% | 0.3% | 0.3% |

## LiDAR lost for the whole drive

The same models and roads, with no LiDAR points for any lane choice (the brakes keep theirs). Nothing was retrained for it.

| Driver | Arrived, normal | Arrived, flipped | Each seed, flipped | Crashed, flipped | Blocked lane, flipped |
|---|---|---|---|---|---|
| **Causal, camera + LiDAR** | 98.7% | 95.7% | 95%, 92%, 100% | 0.7% | 27% |
| Trained with random light | 98.0% | 97.7% | 98%, 98%, 97% | 1.7% | 33% |
| LiDAR only, plain | 64.7% | 65.0% | 65%, 68%, 62% | 5.7% | 53% |

Causal, camera + LiDAR minus Trained with random light, arrived in flipped light: -2.0 points (95% range -8.0 to +3.7).

Causal, camera + LiDAR minus LiDAR only, plain, arrived in flipped light: +30.7 points (95% range +21.3 to +40.3).

## Discovery: what changes the picture, and what changes the outcome

The same driving plan twice with one thing changed, on training roads.

| Changed | Camera, average change per pixel (0-255) | LiDAR rays that change | Average change in reward | Arrived or not changed |
|---|---|---|---|---|
| Nothing (simulator noise) | 0.0 | 0.0% | 0.00 | 0 of 30 |
| Lighting | 69.6 | 0.0% | 0.00 | 0 of 30 |
| Lane with slow cars | 10.2 | 8.9% | 118.84 | 25 of 30 |
