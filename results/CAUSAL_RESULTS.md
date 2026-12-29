# Causal PPO: results on unseen roads

100 unseen roads, each driven in normal and in flipped light with everything else the same. Three training seeds per driver (300 drives per light). LiDAR gives no lane gaps on half of the decisions. Every driver except the control trained only where the lighting always matched the blocked lane.

## Arrived

| Driver | Normal light | Flipped light | Each seed, flipped | Lost when flipped (95% range) |
|---|---|---|---|---|
| **Causal PPO** (penalty + adjustment) | 98.7% | 98.7% | 98%, 98%, 100% | 0 points (0 to 0) |
| Plain PPO, learned the shortcut | 98.0% | 36.3% | 29%, 31%, 49% | 62 points (49 to 73) |
| Light hidden by hand | 99.7% | 99.7% | 100%, 99%, 100% | 0 points (0 to 0) |
| Trained with random light (control) | 99.7% | 100.0% | 100%, 100%, 100% | 0 points (-2 to 0) |
| Penalty only | 98.7% | 98.7% | 98%, 98%, 100% | 0 points (0 to 0) |
| Adjustment only, no retraining | 67.7% | 67.7% | 74%, 63%, 66% | 0 points (0 to 0) |

## Causal PPO minus the others, flipped light

| Compared with | Arrived, points (95% range) |
|---|---|
| Plain PPO, learned the shortcut | +62.3 (+49.7 to +74.0) |
| Light hidden by hand | -1.0 (-4.0 to +1.0) |
| Trained with random light (control) | -1.3 (-4.0 to +0.0) |
| Penalty only | +0.0 (+0.0 to +0.0) |
| Adjustment only, no retraining | +31.0 (+21.0 to +41.0) |

The ranges draw both roads and training seeds again. With three seeds they are rough.

## Time in the blocked lane and crashes

| Driver | Blocked lane, normal | Flipped | Crashed, normal | Flipped |
|---|---|---|---|---|
| **Causal PPO** (penalty + adjustment) | 25% | 25% | 1.3% | 1.3% |
| Plain PPO, learned the shortcut | 10% | 74% | 0.0% | 11.7% |
| Light hidden by hand | 23% | 23% | 0.0% | 0.0% |
| Trained with random light (control) | 22% | 22% | 0.3% | 0.0% |
| Penalty only | 25% | 26% | 1.3% | 1.3% |
| Adjustment only, no retraining | 40% | 40% | 8.7% | 8.7% |

## Discovery: what causes the outcome

20 training roads, 4 fixed driving plans each. One thing is changed at a time.

| Changed | Average change in reward | Arrived or not changed | Inputs it moves | A cause? |
|---|---|---|---|---|
| Nothing (simulator noise) | 0.01 | 0 of 80 | none | - |
| Lighting | 0.01 | 0 of 80 | light | no |
| LiDAR lost | 0.00 | 0 of 80 | gap_left, gap_right | no |
| Lane with slow cars | 69.97 | 35 of 80 | gap_left, gap_right, across, speed | yes |
| Our first lane choice | 13.63 | 1 of 80 | gap_left, gap_right, across, speed | yes |

Inputs moved only by things that cause nothing: **light**. A full drive earns about 300 reward.
