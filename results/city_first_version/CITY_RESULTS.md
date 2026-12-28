# City driving: results on unseen roads

Limit 30 km/h. 50 test roads per scenario, each driven once. No driver was tuned on these roads.

## Reached the destination

| Scenario | PPO decisions + planner | Planner | Pure pursuit | PPO steering + braking (old best) |
|---|---|---|---|---|
| Light traffic | 100% | 98% | 58% | 66% |
| Heavy traffic | 78% | 70% | 34% | 16% |
| Constantly flowing | 94% | 90% | 72% | 92% |
| Broken-down cars, cones | 66% | 86% | 32% | 30% |
| Two-lane roads | 92% | 86% | 56% | 14% |
| Long routes | 60% | 50% | 14% | 6% |
| **All six** | 82% | 80% | 44% | 37% |

## Crashed

| Scenario | PPO decisions + planner | Planner | Pure pursuit | PPO steering + braking (old best) |
|---|---|---|---|---|
| Light traffic | 0% | 2% | 28% | 32% |
| Heavy traffic | 6% | 12% | 34% | 42% |
| Constantly flowing | 6% | 10% | 12% | 4% |
| Broken-down cars, cones | 0% | 0% | 24% | 28% |
| Two-lane roads | 4% | 10% | 28% | 12% |
| Long routes | 8% | 14% | 50% | 42% |
| **All six** | 4% | 8% | 29% | 27% |

## Everything together

| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre | Jerk (m/s³) | Hard brakes per drive |
|---|---|---|---|---|---|---|---|---|
| PPO decisions + planner | 82% (77%–86%) | 4% | 0% | 14% | 19 km/h | 0.12 m | 1.8 | 1.0 |
| Planner | 80% (75%–84%) | 8% | 0% | 12% | 20 km/h | 0.10 m | 2.0 | 1.3 |
| Pure pursuit | 44% (39%–50%) | 29% | 15% | 11% | 23 km/h | 0.06 m | 4.5 | 2.3 |
| PPO steering + braking (old best) | 37% (32%–43%) | 27% | 27% | 9% | 23 km/h | 0.98 m | 4.4 | 1.8 |

## Is the difference more than luck?

The same roads for both drivers, counting only roads where one crashed and the other did not.

| Compared | Only the first crashed | Only the second crashed | Chance of a gap this big by luck |
|---|---|---|---|
| PPO decisions + planner / Planner | 8 | 20 | 3.6% |
| PPO decisions + planner / Pure pursuit | 5 | 81 | under 0.1% |
| PPO decisions + planner / PPO steering + braking (old best) | 8 | 76 | under 0.1% |
| Planner / Pure pursuit | 11 | 75 | under 0.1% |
| Planner / PPO steering + braking (old best) | 15 | 71 | under 0.1% |
| Pure pursuit / PPO steering + braking (old best) | 42 | 34 | 42.2% |

**PPO decisions + planner, its 12 crashes:** 5 sideswipe, 4 oncoming, 3 crossing. In 8 of them our car was standing still when it was hit.

**Planner, its 24 crashes:** 13 oncoming, 7 sideswipe, 4 crossing. In 11 of them our car was standing still when it was hit.
