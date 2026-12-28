# CARLA city test, first full run (2026-12-27)

CARLA 0.9.16 on a Kaggle CPU machine with graphics off. Planner alone (no PPO), 30 km/h limit, 10 routes of about 400 m, 80 cars and 26-30 pedestrians.
Positions of cars and people come from the simulator, not from sensors, so darkness and rain do not affect what the planner sees.

| Measure | All 10 | Day (5) | Night rain (5) |
|---|---|---|---|
| Arrived | 6 | 2 | 4 |
| Stuck (stood still 2 min) | 3 | 3 | 0 |
| Crashed | 1 | 0 | 1 |
| Red lights run | 0 | 0 | 0 |
| Distance driven | 2.6 km | 0.9 km | 1.7 km |

| Route | Weather | Outcome | Metres | Average km/h | Lane offset (m) | Jerk |
|---|---|---|---|---|---|---|
| 0 | day | arrived | 408 of 415 | 14.9 | 0.02 | 8.34 |
| 1 | night rain | arrived | 410 of 418 | 14.9 | 0.05 | 9.31 |
| 2 | day | stuck | 115 of 391 | 2.8 | 0.05 | 5.25 |
| 3 | night rain | arrived | 386 of 394 | 14.4 | 0.03 | 8.45 |
| 4 | day | stuck | 16 of 410 | 0.4 | 0.0 | 3.54 |
| 5 | night rain | arrived | 386 of 394 | 9.5 | 0.02 | 4.63 |
| 6 | day | arrived | 387 of 394 | 9.3 | 0.01 | 5.14 |
| 7 | night rain | arrived | 393 of 401 | 13.3 | 0.04 | 10.4 |
| 8 | day | stuck | 5 of 386 | 0.1 | 0.0 | 3.39 |
| 9 | night rain | crash | 83 of 404 | 5.4 | 0.0 | 8.83 |

Route 9: a car doing 7 km/h touched ours just after ours had stopped (0 km/h at contact, but it had been moving within the last second).

Ten routes is too few for a reliable rate. The first GPU run (notebook version 2) drove nothing because of a connection bug in the notebook, since fixed.

## Run 2: the same drives with a report of what the car waits for (Kaggle version 5, 2026-12-27)

Same driving rules, same result: 6 arrived, 3 stuck, 1 crash. What the reports show, and what was changed afterwards:

| What happened | Cause | Change |
|---|---|---|
| Routes 4 and 8 stood through several lights | At red we wait anyway; at green the planner still found no safe gap. Likely because it expected cars waiting at their own red light to drive off (inferred, not logged directly) | Cars are now expected to stop at their red light |
| Route 2 froze with "nothing clear" | Seen in the report: a car stood close behind us at a slight angle, others behind it, and nothing blocked the lane ahead | Cars coming from behind are expected to look out for us, since we never leave our lane in CARLA |
| Route 9 crash | A car 5 m behind touched ours. Our speed had jumped between 10, 1.6, 5.8 and 0 km/h in the last 3 s | Pedals now learn how strongly the car responds, and brake smoothly |
| Found in the stand-in city, not on Kaggle | Our car could change its mind while braking for yellow and drive on into red | The decision to stop is kept |

The changes are tested in the stand-in city only (`tests/test_carla_fixes.py`). 32 MetaDrive drives gave exactly the saved results, so those numbers still hold. A 20-route CARLA run with the changes is Kaggle version 6; its first 10 routes are the same as above.

## Run 3: 20 routes with the fixes (Kaggle version 6, 2026-12-27)

| Measure | Before the fixes (routes 0-9) | After, same routes | After, new routes (10-19) | After, all 20 |
|---|---|---|---|---|
| Arrived | 6 | 8 | 7 | 15 |
| Stuck (stood still 2 min) | 3 | 1 | 1 | 2 |
| Out of time (4 min) | 0 | 1 | 1 | 2 |
| Crashed | 1 | 0 | 1 | 1 |
| Red lights run | 0 | 0 | 0 | 0 |
| Distance driven | 2.6 km | 3.6 km | 3.5 km | 7.1 km |
| Average jerk | 6.7 | 4.6 | 4.7 | 4.7 |

15 of 20 is a 95% range of 53-89%, so the true rate is still very uncertain.

- **Crash (route 17):** a car hit ours from behind at 26 km/h while ours was pulling away from a junction at 7 km/h, 15 m behind a slow car.
- **Stuck or out of time (5, 8, 11, 15):** mostly red lights, then green lights the car could not use because cars stood just past the junction. Whether it is also too cautious is not settled; the test now logs how much green time is lost to each reason.
- **Jerk** is lower than before but still above the 2 or so seen in MetaDrive.

| Route | Weather | Outcome | Metres | Average km/h | Jerk |
|---|---|---|---|---|---|
| 0 | day | arrived | 408 of 415 | 13.8 | 7.12 |
| 1 | night rain | arrived | 411 of 418 | 15.7 | 1.93 |
| 2 | day | arrived | 383 of 391 | 6.5 | 5.15 |
| 3 | night rain | arrived | 386 of 394 | 11.7 | 4.82 |
| 4 | day | arrived | 402 of 410 | 9.0 | 5.13 |
| 5 | night rain | stuck | 149 of 394 | 3.4 | 3.2 |
| 6 | day | arrived | 387 of 394 | 13.4 | 3.87 |
| 7 | night rain | arrived | 393 of 401 | 12.6 | 4.11 |
| 8 | day | timeout | 248 of 386 | 3.7 | 3.7 |
| 9 | night rain | arrived | 397 of 404 | 9.7 | 6.71 |
| 10 | day | arrived | 393 of 401 | 9.3 | 5.57 |
| 11 | night rain | stuck | 105 of 414 | 1.7 | 3.93 |
| 12 | day | arrived | 385 of 393 | 15.2 | 3.9 |
| 13 | night rain | arrived | 367 of 375 | 14.4 | 4.57 |
| 14 | day | arrived | 410 of 417 | 9.3 | 5.72 |
| 15 | night rain | timeout | 328 of 405 | 4.9 | 3.75 |
| 16 | day | arrived | 407 of 414 | 10.8 | 4.16 |
| 17 | night rain | crash | 347 of 394 | 11.2 | 3.98 |
| 18 | day | arrived | 385 of 393 | 18.5 | 5.52 |
| 19 | night rain | arrived | 398 of 405 | 13.1 | 6.3 |

## Filmed drive (Kaggle version 8, 27 December 2026)

Route 12 again, driven by the planner alone and filmed at 640x360, 5 pictures a second, drawn on a CPU. The route was
picked for being short and in daylight, so this drive is **not** part of the 15 of 20 score.

| Outcome | Distance | Time | Average speed | Cars / people | Red lights run | Average jerk |
|---|---|---|---|---|---|---|
| Arrived | 385 of 393 m | 152 s | 9.1 km/h | 80 / 29 | 0 | 5.0 |

Video: [drive_12.mp4](drive_12.mp4) (27 MB), from version 8 of the private Kaggle notebook `carla_city_test`.
