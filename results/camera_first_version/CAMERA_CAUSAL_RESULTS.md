# Causal learning from camera and LiDAR: results on unseen roads

100 unseen roads, each driven in normal and in flipped light with everything else the same. Three training seeds per driver (300 drives per light). The light changes the camera picture; no input holds the light alone. LiDAR gives no points on half of the decisions. All drivers learned from the same recorded drives, and except for the one with random light only saw pictures where the lighting matched the blocked lane. The causal drivers were also given the same moments in the other light, without being told what to do there.

## Arrived

| Driver | Normal light | Flipped light | Each seed, flipped | Lost when flipped (95% range) |
|---|---|---|---|---|
| **Causal, camera + LiDAR** | 99.0% | 98.3% | 99%, 99%, 97% | 1 points (-1 to 3) |
| Plain, camera + LiDAR | 98.7% | 23.0% | 17%, 24%, 28% | 76 points (66 to 85) |
| Usual fixes: even out and vary brightness | 98.0% | 19.7% | 25%, 16%, 18% | 78 points (70 to 86) |
| Trained with random light | 99.0% | 98.0% | 99%, 96%, 99% | 1 points (-2 to 4) |
| LiDAR only, plain | 98.0% | 98.0% | 98%, 97%, 99% | 0 points (0 to 0) |
| Causal, camera only | 98.7% | 97.7% | 95%, 98%, 100% | 1 points (-2 to 4) |

## Causal, camera + LiDAR minus the others, flipped light

| Compared with | Arrived, points (95% range) |
|---|---|
| Plain, camera + LiDAR | +75.3 (+65.3 to +84.7) |
| Usual fixes: even out and vary brightness | +78.7 (+70.0 to +87.0) |
| Trained with random light | +0.3 (-3.0 to +4.0) |
| LiDAR only, plain | +0.3 (-3.0 to +3.3) |
| Causal, camera only | +0.7 (-3.7 to +5.3) |

The ranges draw both roads and training seeds again. With three seeds they are rough.

## Time in the blocked lane and crashes

| Driver | Blocked lane, normal | Flipped | Crashed, normal | Flipped |
|---|---|---|---|---|
| **Causal, camera + LiDAR** | 24% | 27% | 1.0% | 1.7% |
| Plain, camera + LiDAR | 29% | 85% | 1.3% | 6.3% |
| Usual fixes: even out and vary brightness | 30% | 82% | 1.7% | 5.0% |
| Trained with random light | 34% | 35% | 0.7% | 1.3% |
| LiDAR only, plain | 31% | 31% | 2.0% | 2.0% |
| Causal, camera only | 29% | 32% | 1.3% | 1.3% |

## Discovery: what changes the picture, and what changes the outcome

The same driving plan twice with one thing changed, on training roads.

| Changed | Camera, average change per pixel (0-255) | LiDAR rays that change | Average change in reward | Arrived or not changed |
|---|---|---|---|---|
| Nothing (simulator noise) | 0.0 | 0.0% | 0.00 | 0 of 30 |
| Lighting | 69.6 | 0.0% | 0.00 | 0 of 30 |
| Lane with slow cars | 10.2 | 8.9% | 118.84 | 25 of 30 |
