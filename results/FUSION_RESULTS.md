# Camera, LiDAR and map fusion: results on unseen roads

Limit 30 km/h. Test roads 50-99 in six kinds of traffic, 300 drives per driver, the same drives as `CITY_RESULTS.md`. The fusion model was fixed before it drove any of them. One training seed per model.

## Every driver on the same 300 drives

| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre |
|---|---|---|---|---|---|---|
| **Fusion: camera + LiDAR + map** | 224 of 300, 75% (69%-79%) | 34 (11%) | 0 | 42 (14%) | 18 km/h | 0.14 m |
| LiDAR + map only | 216 of 300, 72% (67%-77%) | 28 (9%) | 0 | 56 (19%) | 17 km/h | 0.16 m |
| Camera + map only | 141 of 300, 47% (41%-53%) | 59 (20%) | 0 | 100 (33%) | 15 km/h | 0.13 m |
| Planner, the teacher (exact car positions) | 242 of 300, 81% (76%-85%) | 19 (6%) | 0 | 39 (13%) | 19 km/h | 0.12 m |
| PPO decisions + planner (exact car positions) | 257 of 300, 86% (81%-89%) | 14 (5%) | 0 | 29 (10%) | 19 km/h | 0.14 m |
| The same, imperfect sensing | 258 of 300, 86% (82%-89%) | 8 (3%) | 0 | 34 (11%) | 19 km/h | 0.15 m |
| Pure pursuit | 152 of 300, 51% (45%-56%) | 67 (22%) | 51 | 30 (10%) | 22 km/h | 0.08 m |

## Fusion minus the others, in percentage points (95% range)

| Compared with | Arrived | Crashed |
|---|---|---|
| LiDAR + map only | +3 (-1 to +6) | +2 (-1 to +6) |
| Camera + map only | +28 (+22 to +34) | -8 (-12 to -4) |
| Planner | -6 (-11 to -2) | +5 (+1 to +9) |
| PPO decisions + planner | -11 (-17 to -6) | +7 (+2 to +12) |
| Pure pursuit | +24 (+16 to +32) | -11 (-19 to -3) |

A range that includes 0 means the gap could be chance.

## One sensor switched off in the fusion model

Same model, no retraining, roads 50-69 only (120 drives).

| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Speed | Off lane centre |
|---|---|---|---|---|---|---|
| Both sensors | 98 of 120, 82% (74%-88%) | 3 (2%) | 0 | 19 (16%) | 18 km/h | 0.16 m |
| Camera off | 97 of 120, 81% (73%-87%) | 4 (3%) | 0 | 19 (16%) | 18 km/h | 0.18 m |
| LiDAR off | 44 of 120, 37% (29%-46%) | 14 (12%) | 0 | 62 (52%) | 12 km/h | 0.17 m |

## By traffic: arrived / crashed, out of 50

| Traffic | Fusion | LiDAR + map | Camera + map | Planner |
|---|---|---|---|---|
| Light traffic | 47 / 3 | 48 / 1 | 35 / 5 | 49 / 0 |
| Heavy traffic | 30 / 4 | 27 / 2 | 18 / 10 | 31 / 2 |
| Constantly flowing | 43 / 6 | 41 / 9 | 34 / 8 | 48 / 2 |
| Broken-down cars, cones | 44 / 3 | 40 / 3 | 20 / 10 | 45 / 3 |
| Two-lane roads | 40 / 7 | 39 / 7 | 26 / 11 | 42 / 6 |
| Long routes | 20 / 11 | 21 / 6 | 8 / 15 | 27 / 6 |

## How it crashed

| Driver | Crashes | Our car was waiting | Most common kinds |
|---|---|---|---|
| Fusion | 34 | 11 | oncoming 14, crossing 9, sideswipe 8 |
| LiDAR + map only | 28 | 13 | oncoming 11, sideswipe 9, crossing 6 |
| Camera + map only | 59 | 16 | sideswipe 26, oncoming 14, crossing 14 |
| Planner | 19 | 10 | oncoming 9, crossing 5, sideswipe 4 |
