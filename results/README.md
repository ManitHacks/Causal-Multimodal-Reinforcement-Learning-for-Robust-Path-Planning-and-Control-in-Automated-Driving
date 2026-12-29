# Results

Raw scores for every experiment. Each `.json` holds a summary and one entry per drive. The two causal comparisons use three training seeds; every other trained model uses one.

| Test | Best driver | Result | Tables |
|---|---|---|---|
| City driving, 300 unseen drives | PPO decisions + planner | 86% arrived, 5% crashed | [CITY_RESULTS.md](CITY_RESULTS.md) |
| Driving from sensors, same 300 drives | Fusion: camera + LiDAR + map | 75% arrived, 11% crashed | [FUSION_RESULTS.md](FUSION_RESULTS.md) |
| Shortcut test from camera + LiDAR, 100 unseen roads x 3 seeds | Causal, level with random-light training | 100% in normal light, 99% flipped (plain: 100% and 21%) | [CAMERA_CAUSAL_RESULTS.md](CAMERA_CAUSAL_RESULTS.md) |
| Shortcut test with the light as a number, 100 unseen roads x 3 seeds | Causal PPO, level with two simpler fixes | 99% in normal light, 99% flipped (plain PPO: 98% and 36%) | [CAUSAL_RESULTS.md](CAUSAL_RESULTS.md) |
| CARLA downtown, 20 routes | Planner alone | 15 arrived, 1 crashed | [CARLA_RESULTS.md](carla/CARLA_RESULTS.md) |
| Lighting test in CARLA, models trained in MetaDrive only (in progress) | Causal, 2 seeds | 11 of 18 and 12 of 17 arrived in flipped light (plain: 2 of 18) | [CARLA_CAUSAL_RESULTS.md](carla/CARLA_CAUSAL_RESULTS.md) |
| Light traffic, 100 unseen roads | PPO steering + rule-based braking, 20 km/h | 90% arrived, 93% collision-free | [experiment log](../docs/EXPERIMENTS.md#phase-1-results-ppo-on-lidar) |
| Slow cars in both lanes, 100 unseen roads | PPO lane choice | 100% arrived, no crashes | [experiment log](../docs/EXPERIMENTS.md#busy-traffic-in-both-lanes) |
| Weaving cars, 300 unseen drives | Careful rule, not PPO | 68% arrived, no crashes | [experiment log](../docs/EXPERIMENTS.md#weaving-traffic-mixed-speeds-and-lane-changes) |

The tests differ in difficulty, so compare drivers only within the same test.

## Files

| Files | What they are |
|---|---|
| `city_*_test.json` | City driving on the final unseen roads (50-99) |
| `city_first_version/` | An earlier planner on roads 0-49, before the last fixes |
| `fusion_test*.json` | The fusion model, its single-sensor versions, and one sensor switched off |
| `fusion_check_*.json` | Checks on training roads, used to choose between fusion versions; not test scores |
| `phase4_*_test.json` | The causal comparison: six drivers, three seeds each |
| `causal_discovery.json` | What each change in the simulator did to the outcome |
| `phase4_pilot_*`, `phase4_first_try/` | Checks on training roads, used to choose the learning rate; not test scores |
| `camera_*_test.json` | The camera + LiDAR causal comparison: seven drivers, three seeds each |
| `camera_*_nolidar.json` | The same with LiDAR lost for the whole drive |
| `camera_discovery.json` | What each change did to the picture, the LiDAR and the outcome |
| `camera_first_version/` | An earlier camera test in which the car's own speed gave the answer away; see the log |
| `phase2_fog_*` | The first shortcut test, one seed |
| `phase2_shortcut_*`, `phase2_control_*` | Its first, easier version |
| `phase2_fogbug_*`, `phase2_steering_*` | Failed attempts, explained in the log |
| `phase2_fog15k_*`, `phase2_fog20k_*` | Shorter trainings (15,000 and 20,000 decisions) tried before settling on 40,000 |
| `*_weaving_test.json`, `*_busy_test.json` | Traffic in both lanes |
| `ppo_lidar_run*`, `pure_pursuit*`, `idm.json` | Phase 1 |
| `*_progress.jsonl` | Training curves |
| `replay.html` | The first 12 shortcut-test roads side by side; download it and open it in a browser |

Files with `train` in the name were scored on training roads. The `driver` field inside a file may name a local path from the time of the run, such as `runs/fusion/m5.pt`, now `models/fusion.pt`, or `runs/camera/camera_causal_s0.pt`, now `models/camera_causal_s0.pt`.

```bash
.venv/bin/python tools/city_tables.py     # rebuild CITY_RESULTS.md
.venv/bin/python tools/fusion_tables.py   # rebuild FUSION_RESULTS.md
.venv/bin/python tools/causal_tables.py   # rebuild CAUSAL_RESULTS.md
.venv/bin/python tools/camera_tables.py   # rebuild CAMERA_CAUSAL_RESULTS.md
```
