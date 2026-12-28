# City driving: results on unseen roads

Limit 30 km/h. Test roads 50-99 in each of six scenarios, each driven once: 300 drives per driver. Nothing in the planner work used these roads. An earlier version was scored on roads 0-49; see `city_first_version/`.

Imperfect sensing: other cars are seen 0.2 s late, 5% are missed at each step, with errors of about 0.15 m, 2 degrees and 0.3 m/s.

## Reached the destination

| Scenario | PPO decisions + planner | The same, imperfect sensing | Planner | Pure pursuit | PPO steering + braking (old best) |
|---|---|---|---|---|---|
| Light traffic | 100% | 100% | 98% | 66% | 88% |
| Heavy traffic | 66% | 66% | 62% | 36% | 24% |
| Constantly flowing | 100% | 100% | 96% | 70% | 86% |
| Broken-down cars, cones | 92% | 96% | 90% | 44% | 36% |
| Two-lane roads | 92% | 96% | 84% | 72% | 10% |
| Long routes | 64% | 58% | 54% | 16% | 8% |
| **All six** | 86% | 86% | 81% | 51% | 42% |

## Crashed

| Scenario | PPO decisions + planner | The same, imperfect sensing | Planner | Pure pursuit | PPO steering + braking (old best) |
|---|---|---|---|---|---|
| Light traffic | 0% | 0% | 0% | 12% | 12% |
| Heavy traffic | 6% | 0% | 4% | 36% | 38% |
| Constantly flowing | 0% | 0% | 4% | 10% | 8% |
| Broken-down cars, cones | 4% | 0% | 6% | 12% | 10% |
| Two-lane roads | 6% | 2% | 12% | 18% | 12% |
| Long routes | 12% | 14% | 12% | 46% | 50% |
| **All six** | 5% | 3% | 6% | 22% | 22% |

## Everything together

| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre | Jerk (m/s³) | Hard brakes per drive |
|---|---|---|---|---|---|---|---|---|
| PPO decisions + planner | 86% (81%–89%) | 5% | 0% | 10% | 19 km/h | 0.14 m | 1.8 | 1.2 |
| The same, imperfect sensing | 86% (82%–90%) | 3% | 0% | 11% | 19 km/h | 0.15 m | 2.2 | 1.4 |
| Planner | 81% (76%–85%) | 6% | 0% | 13% | 19 km/h | 0.12 m | 2.0 | 1.4 |
| Pure pursuit | 51% (45%–56%) | 22% | 18% | 10% | 22 km/h | 0.08 m | 4.0 | 2.5 |
| PPO steering + braking (old best) | 42% (37%–48%) | 22% | 25% | 11% | 23 km/h | 0.97 m | 4.4 | 2.0 |

## Is the difference more than luck?

The same roads for both drivers, counting only roads where one crashed and the other did not.

| Compared | Only the first crashed | Only the second crashed | Chance of a gap this big by luck |
|---|---|---|---|
| PPO decisions + planner / The same, imperfect sensing | 10 | 4 | 18.0% |
| PPO decisions + planner / Planner | 9 | 14 | 40.5% |
| PPO decisions + planner / Pure pursuit | 10 | 63 | under 0.1% |
| PPO decisions + planner / PPO steering + braking (old best) | 8 | 59 | under 0.1% |
| The same, imperfect sensing / Planner | 5 | 16 | 2.7% |
| The same, imperfect sensing / Pure pursuit | 6 | 65 | under 0.1% |
| The same, imperfect sensing / PPO steering + braking (old best) | 2 | 59 | under 0.1% |
| Planner / Pure pursuit | 11 | 59 | under 0.1% |
| Planner / PPO steering + braking (old best) | 16 | 62 | under 0.1% |
| Pure pursuit / PPO steering + braking (old best) | 41 | 39 | 91.1% |

**PPO decisions + planner, its 14 crashes:** 7 sideswipe, 4 crossing, 3 oncoming. In 4 of them our car was standing still when it was hit.

**Planner, its 19 crashes:** 9 oncoming, 5 crossing, 4 sideswipe, 1 rear-ended. In 10 of them our car was standing still when it was hit.
