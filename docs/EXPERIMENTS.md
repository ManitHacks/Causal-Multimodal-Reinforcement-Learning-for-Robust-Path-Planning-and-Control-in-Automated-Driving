# Experiment log

Every experiment, with settings, limits and what went wrong. The short version is in the [main README](../README.md). Run all commands from the project folder.

**Question:** can a causal method stop a driving policy from learning false shortcuts, such as "night means heavy traffic"?

**Status:** the best driver is PPO choosing lane and pace on top of a predictive planner, tested in six kinds of traffic in MetaDrive. Phase 1 was PPO steering on LiDAR. Phase 2 shows that plain PPO relies on a false lighting clue and fails when it flips (one training seed). Phase 3 drives from camera, LiDAR and map: it finishes 75% of unseen drives, but the camera adds little that we can measure. Phase 4, the causal method, removes the false clue over three training seeds, but no better than hiding the light by hand. Phase 4b does the same with the clue inside a camera picture, where the causal driver holds at 99% and plain training falls to 21%, but random-light training does about as well. Phase 4c takes that model to CARLA: after practice there, causal finishes 50 of 51 unseen drives in flipped light and plain none.

## City driving: the planner

`cmdrive/planner.py` replaces "steer, then brake if something is close" with a driver that predicts where nearby cars could go and only does what stays clear of them. Full tables: [`results/CITY_RESULTS.md`](../results/CITY_RESULTS.md).

300 drives per driver on unseen roads, across six kinds of traffic, with a 30 km/h limit:

| Driver | Arrived (95% range) | Crashed | Left the road | Jam or timeout | Off lane centre |
|---|---|---|---|---|---|
| **PPO decisions + planner** | **86%** (81%-89%) | 5% | 0% | 10% | 0.14 m |
| The same, imperfect sensing | 86% (82%-90%) | 3% | 0% | 11% | 0.15 m |
| Planner alone | 81% (76%-85%) | 6% | 0% | 13% | 0.12 m |
| Pure pursuit | 51% (45%-56%) | 22% | 18% | 10% | 0.08 m |
| PPO steering + braking (best of phase 1) | 42% (37%-48%) | 22% | 25% | 11% | 0.97 m |

The planner is what made the difference. PPO on top crashed less on roads 0-49 (4% against 8%), but on the final roads that gap (5% against 6%) could be chance.

**What was wrong, and what fixed it.** Failures were sorted by cause on 80 training roads per driver and traffic level, then fixed in this order:

| Cause | Seen in | Solved together with | Fix |
|---|---|---|---|
| A. Cutting corners, then touching the edge line | Pure pursuit: 12 of 80 drives | D | Steering that follows the lane centre and its curve |
| D. Drifting out of the outer lane | PPO steering: 20 of 80 in heavy traffic | A | Same |
| B. Blind to crossing cars | Junction crashes at 90-130 degrees | C, E | Predict every path a car could take; enter a junction only if there is time to clear it |
| C. Side contact when lanes merge | Crashes at 10-25 degrees | B, E | Let cars in once they start to move over; never change into a lane someone else is entering |
| G. Stuck behind a broken-down car | Jams on roads with accidents | C | Stop further back, then steer around it |
| E. Stop-start braking | Every driver | B, C | Plan a gentle stop early; limit how fast the pedals change |
| F. Gridlock | 10-13% of drives | not solved | The simulator's cars block each other; our car waits behind them |

**Limits**

- **The planner knows more than the older drivers.** It reads exact positions, headings and speeds of cars within 50 m from the simulator. Pure pursuit and PPO steering use LiDAR distances. A real car would need a detection and tracking system for this.
- **It is not collision-free,** and simulation alone cannot show that a driver is safe on a real road.
- It was tuned on training roads 1000-1099. A first version was scored on test roads 0-49; that showed the car could never pull out from behind a parked car, which was fixed. The final scores therefore use test roads 50-99, which had not been used for this work.
- PPO's part comes from one training seed, trained before that last fix.
- Cars the simulator places on top of the start position are removed, for every driver. A car standing still for 60 s counts as a jam.

```bash
.venv/bin/python -m cmdrive.eval_city planner --out results/city_planner_test.json   # add --noise for imperfect sensing
.venv/bin/python -m cmdrive.city_env --out runs/city_ppo_s0                          # PPO choosing lane and pace
.venv/bin/python -m cmdrive.watch_city models/city_ppo_s0.zip --scenario heavy --roads 60 92 # live 3D window
.venv/bin/python tools/city_tables.py                                                # rebuild the tables
```

## Phase 3: camera, LiDAR and map fusion

A small transformer (454,000 weights, about 18 ms per decision on one CPU thread) picks the acceleration and lane from a front camera, one ring of LiDAR and the lane map. Unlike the planner, it never gets the positions of other cars. Full tables: [`results/FUSION_RESULTS.md`](../results/FUSION_RESULTS.md).

The same 300 unseen drives as above:

| Driver | Arrived (95% range) | Crashed | Jam or timeout |
|---|---|---|---|
| **Fusion: camera + LiDAR + map** | 75% (69%-79%) | 11% | 14% |
| LiDAR + map only | 72% (67%-77%) | 9% | 19% |
| Camera + map only | 47% (41%-53%) | 20% | 33% |
| Planner, its teacher (exact car positions) | 81% (76%-85%) | 6% | 13% |

- **LiDAR does most of the work.** Fusion against LiDAR + map is +3 points for arriving and +2 for crashing, and both gaps could be chance. Switching the camera off in the fusion model changes almost nothing (98 against 97 of 120 drives); switching LiDAR off drops it to 44.
- **It is worse than its teacher:** 6 points fewer arrivals and 5 more crashes, both beyond chance.
- **None of the 300 drives left the road,** but steering follows the lane map with a hand-written controller. The model only learns speed and lane choice.

**How it was trained.** It is imitation learning, not reinforcement learning. The planner drove first and the model copied it. Then the model drove and the planner recorded what it would have done (DAgger), four rounds in all. Hard braking counts three times as much when it picks an action, which cut crashes from 19 to 13 on 120 held-back training drives.

**Limits**

- One training seed per model.
- The single-sensor models learned from drives made by the fusion models, not their own, and the braking setting was chosen for fusion. That may put them at a disadvantage.
- The camera picture is only 96 x 54 pixels and faces forward. These roads have no traffic lights, signs or pedestrians, which is where a camera should matter most.

```bash
.venv/bin/python -m cmdrive.eval_city models/fusion.pt:careful=3 --split test --skip 50 --roads 50 --workers 2 --out results/fusion_test.json
.venv/bin/python tools/fusion_tables.py   # rebuild the tables
```

The full recipe, which takes several hours on an M3 Mac:

```bash
F() { .venv/bin/python -m cmdrive.fusion "$@"; }
# four rounds of practice; the first models (m0-m3) used a coarser LiDAR view
F collect --out runs/fusion/round0.npz --drives 96 --seed 0                                    # the planner drives
F train runs/fusion/round0.npz --out runs/fusion/m0.pt --epochs 9 --no-paths
F collect --out runs/fusion/round1.npz --drives 96 --seed 1 --model runs/fusion/m0.pt          # the model drives, the planner corrects
F train runs/fusion/round{0,1}.npz --out runs/fusion/m1.pt --epochs 9 --no-paths
F collect --out runs/fusion/round2.npz --drives 96 --seed 2 --model runs/fusion/m1.pt
F train runs/fusion/round{0,1,2}.npz --out runs/fusion/m2.pt --epochs 10 --no-paths
F collect --out runs/fusion/round3.npz --drives 192 --seed 3 --model runs/fusion/m2.pt
F train runs/fusion/round{0,1,2,3}.npz --out runs/fusion/m3.pt --epochs 12 --no-paths
F collect --out runs/fusion/round4.npz --drives 192 --seed 4 --model runs/fusion/m3.pt:careful=3
# the published model, with the sharper view; add --sensors lidar or --sensors camera for the single-sensor models
F train runs/fusion/round{0,1,2,3}.npz --out runs/fusion/m4.pt --epochs 10
F train runs/fusion/round{0,1,2,3,4}.npz --out runs/fusion/m5.pt --epochs 6 --start runs/fusion/m4.pt   # = models/fusion.pt
```

The training code changed a little between the early rounds (averaged weights, smaller batches), so m0-m3 will not come out identical.

## Phase 1 results: PPO on LiDAR

Each driver attempts the same 100 test roads once. PPO never sees these roads in training.

**Best of phase 1: PPO steering, rule-based LiDAR braking and a speed limit**

| Driver | Success (95% range) | Collision-free | Left the road | Mean speed | Mean lane offset |
|---|---|---|---|---|---|
| **Hybrid (PPO run 4), 30 km/h** | 78% (69%–85%) | 80% | 1% | 27 km/h | 1.11 m |
| Pure pursuit, 30 km/h | 62% (52%–71%) | 80% | 18% | 27 km/h | 0.07 m |
| **Hybrid (PPO run 4), 20 km/h** | 90% (83%–94%) | 93% | 1% | 19 km/h | 1.06 m |
| Pure pursuit, 20 km/h | 76% (67%–83%) | 94% | 16% | 19 km/h | 0.07 m |

PPO only steers here; both drivers use the same braking rule and speed limit. Run 4 was picked on training roads (87% success, against 86% for run 3 and 78% for run 5), and only it was scored with braking on the test roads.
The hybrid finishes more roads because it leaves the road less. It does not collide less, and it drives about 1 m off the lane centre.

**Without a speed limit**

| Driver | Success (95% range) | Collision-free | Left the road | Mean speed |
|---|---|---|---|---|
| Pure pursuit | 63% (53%–72%) | 80% | 17% | 30 km/h |
| IDM | 54% (44%–63%) | 68% | 14% | 28 km/h |
| PPO run 1 (2M steps) | 4% (2%–10%) | 49% | 53% | 44 km/h |
| PPO run 2 (2M steps) | 0% (0%–4%) | 37% | 53% | 40 km/h |
| PPO run 3 (4M steps) | 0% (0%–4%) | 47% | 57% | 41 km/h |

**With an external speed limiter** (`--max-kmh`), without rule-based braking for PPO

| Driver | Success (95% range) | Collision-free | Left the road | Mean speed |
|---|---|---|---|---|
| PPO run 3, 30 km/h | 58% (48%–67%) | 68% | 10% | 27 km/h |
| PPO run 4, 30 km/h | 52% (42%–62%) | 57% | 6% | 28 km/h |
| PPO run 5, 30 km/h | 48% (38%–58%) | 77% | 30% | 28 km/h |
| Pure pursuit, 30 km/h | 62% (52%–71%) | 80% | 18% | 27 km/h |
| PPO run 3, 20 km/h | 86% (78%–92%) | 89% | 2% | 19 km/h |
| PPO run 4, 20 km/h | 87% (79%–92%) | 90% | 2% | 20 km/h |
| PPO run 5, 20 km/h | 86% (78%–92%) | 91% | 5% | 20 km/h |
| Pure pursuit, 20 km/h | 76% (67%–83%) | 94% | 16% | 19 km/h |

**PPO has learned to steer, but not to brake.** Without a limit it drives too fast and finishes no roads. The limiter is a hand-written rule, so those rows are a hybrid, not PPO alone.
The limiter idea came from run 3's failures on training roads. All PPO results are from one training seed.

What each run showed:

1. **Run 1:** training was unstable. Updates were too large and based on too few roads.
2. **Run 2:** updates were steadier, but the policy held full throttle and never braked, because its throttle output had drifted past the limit.
3. **Run 3:** the average action is kept in range. Steering is usable, but the policy still drives too fast.
4. **Run 4 (4M steps):** trained with the 30 km/h limit built in. It left the road less often but hit more cars than run 3. On 100 training roads it never braked, even with a car within 20 m (0% of 4,107 steps; pure pursuit braked on 29%).
5. **Run 5 (4M steps):** crash penalty raised from 5 to 50, otherwise the same as run 4. Collisions fell, but the car left the road far more often (30% against 6%), so success did not improve. It still never braked near traffic (0% of 3,150 steps on 100 training roads).

- **Success** means reaching the destination. The range is a 95% confidence interval over roads, not over training seeds.
- **Pure pursuit** steers along the lane centre using the map and brakes using LiDAR.
- **IDM** is MetaDrive's built-in rule-based driver, which reads the simulator's true state.

## Phase 4: the causal method

The world is the one from phase 2: slow cars in one lane, LiDAR gaps missing on half of the decisions, and lighting that always matches the blocked lane in training. The aim is a policy that ignores the light **without** ever training on random light and without being told that the light is the problem.

| Driver, three seeds | Arrived, normal | Arrived, flipped | Crashed, flipped |
|---|---|---|---|
| **Causal PPO** (penalty + adjustment) | 98.7% | 98.7% | 1.3% |
| Plain PPO | 98.0% | 36.3% | 11.7% |
| Light hidden by hand | 99.7% | 99.7% | 0.0% |
| Trained with random light (control) | 99.7% | 100.0% | 0.0% |
| Penalty only | 98.7% | 98.7% | 1.3% |
| Adjustment only, on plain PPO | 67.7% | 67.7% | 8.7% |

All tables, with ranges: [CAUSAL_RESULTS.md](../results/CAUSAL_RESULTS.md).

**How it works**

1. **Discovery.** On training roads, drive the same plan twice and change one thing: the light, the LiDAR, the lane with the slow cars, or our first lane choice. An input that is moved only by things that never alter the outcome is a false input. This named the light and nothing else.
2. **Penalty.** During training, swap the false input with one from another moment and penalise PPO if its choice changes.
3. **Adjustment.** When driving, average the choice over the light values seen in training (the backdoor adjustment).

**What it shows**

- The causal policy beats plain PPO by 62 points in flipped light (rough 95% range 50 to 74, over roads and seeds).
- **It does not beat hiding the light** (-1 point, -4 to +1) or random light (-1.3, -4 to 0). In this world the false clue is one number, so removing it by hand is easy.
- The penalty did all the work. The adjustment on top changed no result, and on its own it makes plain PPO steady but poor: 68% in both lights.
- Discovery needs a simulator where one thing can be changed at a time. It cannot be done this way from recorded drives.

**The crashes.** The causal policy crashed on roads 27 and 31 with seeds 0 and 1. Each time LiDAR dropped out halfway through a lane change, and the policy, which has no memory, was close to undecided and steered back into the slow car. The random-light control crashed the same way on road 27. Not fixed, because these are test roads: a fix needs new ones.

**What went wrong first**

- With learning rate 3e-4, as in phase 2, the causal policy finished 92% and the hidden-light policy 78% of 60 training roads. Both were undertrained. A pilot with 1e-3 (seed 10, 100 training roads) gave 99% for both, so all final runs use 1e-3, including plain PPO and the control.
- The penalty alone was not enough in a small toy test: a policy that was nearly undecided could be tipped by a tiny leftover effect of the light. The adjustment was added for that.

All settings were fixed on training roads before the final runs. Seeds 0, 1 and 2, 40,000 decisions each.

```bash
.venv/bin/python -m cmdrive.causal --roads 20 --plans 4 --workers 4 --out results/causal_discovery.json
T="--steps 40000 --envs 4 --lidar-dropout 0.5 --lr 1e-3 --seed 0"   # in zsh, write ${=T} below
.venv/bin/python -m cmdrive.train $T --shortcut 1.0 --causal results/causal_discovery.json --out runs/phase4_causal_s0
.venv/bin/python -m cmdrive.train $T --shortcut 1.0 --out runs/phase4_shortcut_s0
.venv/bin/python -m cmdrive.train $T --shortcut 1.0 --hide-light --out runs/phase4_hidden_s0
.venv/bin/python -m cmdrive.train $T --shortcut 0.5 --out runs/phase4_control_s0
# add :raw for the penalty only, :adjust for the adjustment only, --hide-light for the hidden-light policy
.venv/bin/python -m cmdrive.eval_shortcut models/phase4_causal_s0.zip --lidar-dropout 0.5 --out results/phase4_causal_s0_test.json
.venv/bin/python tools/causal_tables.py
```

## Phase 4b: the causal method on camera and LiDAR

The same world, but the driver sees a front camera picture (96x54), LiDAR points, the lane map and its own state, through the fusion transformer from phase 3. The lighting changes the sky, the road and the cars in the picture, so no single input holds the false clue. LiDAR gives no points on half of the decisions.

| Driver, three seeds | Arrived, normal | Arrived, flipped | Crashed, flipped |
|---|---|---|---|
| **Causal, camera + LiDAR** | 100.0% | 99.3% | 0.3% |
| Plain, camera + LiDAR | 100.0% | 21.3% | 8.0% |
| Usual fixes: even out and vary brightness | 99.7% | 15.7% | 7.3% |
| Trained with random light | 99.3% | 97.7% | 2.0% |
| LiDAR only, plain | 90.3% | 90.3% | 5.7% |
| Causal, camera only | 100.0% | 99.3% | 0.3% |
| No camera or LiDAR (sanity check) | 63.0% | 63.0% | 0.3% |

With LiDAR lost for the whole drive, in flipped light: causal 95.7%, random light 97.7%, LiDAR only 65.0%. All tables, with ranges: [CAMERA_CAUSAL_RESULTS.md](../results/CAMERA_CAUSAL_RESULTS.md).

**How it works**

1. **Discovery.** Repeat 30 drives with one thing changed. The light changed the picture seven times more than the slow cars did (69.6 against 10.2 out of 255) but altered no outcome; moving the slow cars altered 25.
2. **Recording.** 2,000 drives on 400 training roads, 29,061 moments. Every moment is drawn twice, by day and by night, with everything else the same. PPO is too slow with pictures on this Mac, so the models learn from these recordings instead: Q-learning, a form of offline reinforcement learning.
3. **Causal penalty.** The model is penalised if its preference between the lanes changes when only the light does. It is never told what to do in the other light.

**What it shows**

- Causal beats plain training by 78 points in flipped light (rough 95% range 68 to 88, over roads and seeds) and the usual brightness fixes by 84 (76 to 91).
- **It is not shown to beat random-light training** (+1.7, -0.7 to +4.7). That baseline sees the same recordings, with a light picked at random for each drive, so it too learns from both lights. With LiDAR lost, random light is 2 points ahead (range -4 to +8), also within chance.
- **LiDAR adds nothing we can measure to the finished drives** when the camera works (+0.0, -2 to +2). It does help single choices: on 900 recorded training-road moments in flipped light, camera + LiDAR picks the free lane 88% of the time when LiDAR has a reading, against 82% for camera only.
- The camera does add to LiDAR: 9 points (4 to 15), and 31 (21 to 40) when LiDAR is lost.
- Drivers without sensors still finish 63%: drives last 60 s, and switching lanes blindly is sometimes enough. Read the other scores against that.

**The two failures.** The causal driver failed on 2 of 300 flipped drives and none in normal light. Road 3183, seed 1: it wavered between the lanes, with almost equal scores, and crashed two seconds after turning back towards the blocked lane. Road 3165, seed 2: a tie put it behind the slow cars, and it stayed there for eight decisions, seven of them without LiDAR. In both, a very small leftover effect of the light tipped a near-tie, and there is no memory of the last choice. Not fixed, because these are test roads.

**What went wrong first**

- **The first trial was weak even in normal light (52%).** The model did not know how much time was left, which decides most of the remaining reward and hid the small gain from the right lane. A clock was added and the look-ahead shortened (discount 0.95).
- **The first full version had a leak, found after it was scored.** A LiDAR-only model with its LiDAR switched off still finished 96% of drives. Its own speed gave the lane away: about 16 km/h behind slow cars and 27 km/h in the free lane, so "if slow, change lane" was enough. That version gave causal 98% and plain 23% in flipped light, but could not show that the sensors were needed. Its files are in `results/camera_first_version/`.
- **The fix:** own speed is hidden from every driver, a driver without sensors was added as a check, training was doubled to 5,000 steps, and the final test uses 100 fresh roads (3100-3199). These settings were chosen on 60 separate roads (2400-2459) before the final run.

Seeds 0, 1 and 2, 5,000 steps each, 2 to 17 minutes per model on an M3, 16 for the causal one. The recordings (not in the repo) take about half an hour.

```bash
.venv/bin/python -m cmdrive.camera_causal discover
.venv/bin/python -m cmdrive.camera_causal record
# also: plain, usual_fixes, random_light, lidar_only, causal_camera_only, no_sensors
.venv/bin/python -m cmdrive.camera_causal learn causal --seed 0 --steps 5000 --out models/camera_causal_s0.pt
.venv/bin/python -m cmdrive.camera_causal test models/camera_causal_s0.pt --split camera_test --out results/camera_causal_s0_test.json
.venv/bin/python -m cmdrive.camera_causal test models/camera_causal_s0.pt --split camera_test --lidar-dropout 1 --out results/camera_causal_s0_nolidar.json
.venv/bin/python tools/camera_tables.py
```

## Phase 4c: the causal camera + LiDAR model in CARLA

`cmdrive/carla_causal.py` repeats the lighting test on two motorway lanes in CARLA 0.9.16; `carla_causal.ipynb` runs everything on a Kaggle GPU. All scores so far: [`results/carla/CARLA_CAUSAL_RESULTS.md`](../results/carla/CARLA_CAUSAL_RESULTS.md).

**What went wrong, and what was done:**

| Problem | Cause | Change |
|---|---|---|
| CARLA froze after about 30 practice drives | Not found; switching drawing on and off was the suspect | Drawing stays on; every step saves its work and resumes. 800 drives in a row have worked since |
| CARLA crashed when drawing the test town | It happened after switching from the practice town | CARLA is started directly in the town it needs |
| CARLA still crashes at one place in Town05 | Not found; it depends on the lane our car is in | A scripted driver first drives every test road in both lanes and both lights; roads where CARLA crashes are left out for every model. The check did not catch them all: 3 of the 20 roads were still lost |
| Causal finished exactly half of the roads after practice in CARLA | Its training collapsed onto "always right" after about 500 of 3,000 steps | Every road is also practised mirrored (`--mirror`), with a learning rate of 0.0001 instead of 0.0003 |

With the last change, all three causal seeds finish 16 or 17 of 17 roads in flipped light. Why the training collapses in CARLA and not in MetaDrive is not fully explained. One known difference: every CARLA drive starts in the left lane, against 55% in MetaDrive.

```bash
.venv/bin/python tools/build_carla_notebook.py   # rebuild the notebook after changing the code
.venv/bin/python -m pytest tests/test_carla_causal.py   # runs all steps with a small stand-in for CARLA
# slow cars in both lanes, with a CARLA server running and models/roads from the run above (not scored yet)
.venv/bin/python -m cmdrive.carla_causal test rule --out runs/carla_causal --traffic both --lidar-dropout 0
# the corrected practice, on drives recorded in CARLA
.venv/bin/python -m cmdrive.lane_choice causal --data runs/carla_causal/drives --start models/camera_causal_s0.pt --out runs/carla_causal/carla_causal_s0.pt --steps 3000 --mirror --lr 1e-4
```

## Phase 2: the shortcut test

Slow cars fill one lane of a two-lane road. In training, night always means the left lane is blocked and day means the right.
Each of 100 unseen roads is driven twice with the same cars, changing only the lighting. On half of its decisions PPO gets no LiDAR gaps, as in thick fog.

| Policy | Success, normal light | Success, flipped light | Time in blocked lane, normal | Flipped |
|---|---|---|---|---|
| Shortcut (lighting always matches) | 100% | **30%** (22-40%) | 6% | 85% |
| Control (lighting is random) | 100% | 99% (95-100%) | 26% | 27% |

**Plain PPO learns the false clue and fails when it flips.** The shortcut policy loses 70 points, the control 1 (difference 69, 95% range 60-78, over roads). 68 of its 70 failures are timeouts behind slow cars and 2 are crashes. In normal light the two look equally good on success, so ordinary testing would not reveal the problem.

- One training seed per policy, so the size of the drop could change with another seed.
- A lost reading looks like two empty lanes. The brakes keep working LiDAR, so this tests lane choice only.
- 50% dropout was the lowest of three levels (50, 70, 90%) where, on training roads, a scripted LiDAR-only driver finished at least 95% and one falling back on the light fell below 70% when flipped (it got 20%). No trained policy was used to pick it.
- Training length was set on the control, on training roads. The test roads were first used after the control reached 99% there.

```bash
.venv/bin/python -m cmdrive.train --steps 40000 --envs 4 --seed 0 --shortcut 1.0 --lidar-dropout 0.5 --out runs/phase2_fog_shortcut_s0
.venv/bin/python -m cmdrive.train --steps 40000 --envs 4 --seed 0 --shortcut 0.5 --lidar-dropout 0.5 --out runs/phase2_fog_control_s0
.venv/bin/python -m cmdrive.eval_shortcut models/phase2_fog_shortcut_s0.zip --lidar-dropout 0.5 --out results/phase2_fog_shortcut_s0_test.json
.venv/bin/python -m cmdrive.watch models/phase2_fog_shortcut_s0.zip --lidar-dropout 0.5 --roads 6
```

### Bug fixed: PPO was rewarded for getting stuck

Drives that hit the 60 s limit were treated as unfinished, so PPO added an imagined future reward to them: about 55 for a drive stuck behind traffic against about 33 for one that arrived. With 60,000 decisions both policies learned to stay behind slow cars (`results/phase2_fogbug_*`). Running out of time now ends the drive for good.

All phase 2 policies trained before this had the bug: the first version below, both weaving-traffic policies, and the steering version. Phase 1 runs 3-5 had almost no timeouts at the end of training, so it should matter little there.

### First version, without dropouts

| Policy | Success, normal light | Success, flipped light | Time in blocked lane, normal | Flipped |
|---|---|---|---|---|
| Shortcut (lighting always matches) | 100% | 100% | 13% | 25% |
| Control (lighting is random) | 100% | 100% | 16% | 19% |

**The false clue changes what PPO does, but does not make it fail, so this version of the test is not hard enough.**

- With the light flipped, the shortcut policy spends 12 points more time in the blocked lane (95% range 10–15). The control shifts by 2 points.
- The light mostly decides the lane before LiDAR sees a car. LiDAR then usually overrides it, and switching lanes late costs almost no time (37.4 s against 37.3 s).

How it is set up:

- PPO chooses a lane every 3 seconds. It does not steer: pure pursuit steers, and rules handle braking and the 30 km/h limit.
- It sees brightness, the LiDAR distance to the nearest car in each lane, its position across the road and its speed. Lighting is a number, not a camera image.
- One training seed per policy.

Earlier versions failed because neither policy learned the task: with PPO steering, both stayed behind the slow cars (`results/phase2_steering_*`), and with 240 raw LiDAR rays the control always chose the left lane. Settings were tuned on the control policy only, using training roads.

```bash
.venv/bin/python -m cmdrive.train --steps 15000 --envs 6 --seed 0 --shortcut 1.0 --out runs/phase2_shortcut_s0
.venv/bin/python -m cmdrive.train --steps 15000 --envs 6 --seed 0 --shortcut 0.5 --out runs/phase2_control_s0
.venv/bin/python -m cmdrive.eval_shortcut models/phase2_shortcut_s0.zip --out results/phase2_shortcut_s0_test.json
```

### Busy traffic in both lanes

Each slow car sits in a random lane, 25-40 m after the last, so the way through keeps changing sides. The control policy was not retrained for this. 100 unseen roads, one training seed:

| Driver | Reached the end | Crashes | Cars overtaken |
|---|---|---|---|
| PPO lane choice (control) | 100% | 0 | 398 |
| Never changes lane | 30% | 0 | 82 |

The driver that never changes lane does not crash either: rule-based braking prevents that. What PPO adds is getting past the traffic. The slow cars all drive at about 10 km/h and never change lane.

```bash
.venv/bin/python -m cmdrive.eval_busy models/phase2_control_s0.zip --out results/phase2_control_s0_busy_test.json
.venv/bin/python -m cmdrive.eval_busy stay --out results/stay_busy_test.json
.venv/bin/python -m cmdrive.watch --busy --roads 3 6 0
```

### Weaving traffic: mixed speeds and lane changes

Cars in both lanes drive at 6-18 km/h and change lanes every 3-8 s when the gap is safe. Same control policy, not retrained. 100 unseen roads, 3 drives each, 60 s limit:

| Driver | Reached the end | Crashes in 300 drives | Cars overtaken |
|---|---|---|---|
| PPO lane choice (control) | 60% (51-69%) | 5, on 3 roads | 633 |
| Never changes lane | 57% (47-66%) | 0 | 547 |
| Rule: take the lane with more room | 62% (53-71%) | 2, on 1 road | 609 |

**This PPO policy's lane choice no longer helps clearly here.** Its lead over never changing lane is 3 points (95% range -4 to +10). Nearly all other drives ran out of time behind traffic. The policy sees only the gap ahead in each lane: not whether a car is beside or behind it, and not how fast others drive.

- The first version of this traffic swerved into cars already alongside. That was fixed using the two rule drivers on training roads, before PPO was scored.
- Close calls can go either way between runs, because reacting cars magnify the simulator's tiny drift. Hence 3 drives per road; the ranges resample whole roads.

```bash
.venv/bin/python -m cmdrive.eval_busy models/phase2_control_s0.zip --traffic weaving --repeats 3 --out results/phase2_control_s0_weaving_test.json
.venv/bin/python -m cmdrive.watch --weaving --roads 99 72
```

### Retrained on weaving traffic: PPO did not learn to use the wider view

Two policies were trained on this traffic for 30,000 decisions each (one seed). One had the old view; the other also saw the nearest car ahead and behind in each lane, with their speeds. Speeds come from the simulator, standing in for a tracker. Same 100 unseen roads, 3 drives each:

| Driver | Reached the end | Crashes in 300 drives | Left the road | Cars overtaken |
|---|---|---|---|---|
| Careful rule, wide view | **68%** (58-76%) | **0** | 0 | 704 |
| PPO retrained, wide view | 65% (55-74%) | 3, on 2 roads | 3, on 1 road | 622 |
| PPO retrained, old view | 63% (53-72%) | 3, on 1 road | 3, on 1 road | 623 |
| PPO before retraining | 60% (51-69%) | 5, on 3 roads | 0 | 633 |
| Never changes lane | 57% (47-66%) | 0 | 3, on 1 road | 547 |

- The wide-view PPO picks the left lane in 99% of decisions. Shuffling all the new inputs changes 1% of its choices, so it ignores them.
- The view itself is useful: the hand-written careful rule beats never changing lane by 11 points (95% range 3 to 19) with no crashes.
- **These two policies were trained with the timeout bug described above**, which rewards staying behind slow cars. That may be why they did not learn to dodge; it needs a retrain to tell.
- Road 74: three drivers left the road at the same spot (25.4 s). Not investigated.

```bash
.venv/bin/python -m cmdrive.train --steps 30000 --envs 4 --seed 0 --shortcut 0.5 --traffic weaving --view wide --out runs/phase2_weaving_wide_s0
.venv/bin/python -m cmdrive.eval_busy models/phase2_weaving_wide_s0.zip --traffic weaving --repeats 3 --out results/phase2_weaving_wide_s0_weaving_test.json
.venv/bin/python -m cmdrive.eval_busy careful --traffic weaving --repeats 3 --out results/careful_weaving_test.json
```

### Watch the drives

Live in MetaDrive's 3D window, at up to real speed (test roads 0-99):

```bash
.venv/bin/python -m cmdrive.watch --roads 11 8
```

`results/replay.html` replays the first 12 test roads with normal and flipped lighting side by side. Open it in any browser. To record it again:

```bash
.venv/bin/python -m cmdrive.record_replay
```

## Train and evaluate

```bash
.venv/bin/python -m cmdrive.train --steps 4000000 --envs 6 --seed 0 --max-kmh 30 --out runs/ppo_lidar_run4
.venv/bin/python -m cmdrive.evaluate models/ppo_lidar_run4.zip --max-kmh 30 --lidar-brake --out results/ppo_lidar_run4_brake_test_30kmh.json
.venv/bin/python -m cmdrive.evaluate pure_pursuit --max-kmh 30 --out results/pure_pursuit_test_30kmh.json
```

Training writes checkpoints to `runs/`; continue from one with `--resume`.

## Setup of the experiment

- **Simulator:** [MetaDrive](https://github.com/metadriverse/metadrive) 0.5.0, pinned to one commit
- **Roads:** 200 for training (seeds 1000–1199) and 100 for testing (seeds 0–99), three road blocks each, light traffic
- **Input:** 259 values: 240 LiDAR rays, the car's own state and the route ahead
- **Output:** steering and throttle/brake
- **Reward:** MetaDrive's default (progress and speed, a bonus for arriving, a penalty for crashing or leaving the road)

## CARLA

`carla_city_test.ipynb` drives the planner through CARLA's downtown map with about 80 cars and 30 pedestrians on 10 routes, half in night rain. It runs on a Kaggle GPU (with videos) or on a CPU machine with graphics off (scores only).

Latest run, 2026-12-27, CPU, planner alone: **15 of 20 routes arrived, 4 got stuck or ran out of time, 1 crashed** (hit from behind), no red lights run. Before the latest fixes it was 6 of 10. With 20 routes the true rate is still uncertain. All routes: `results/carla/CARLA_RESULTS.md`. `carla_film.ipynb` films one or two routes.
In CARLA the planner keeps to its lane, obeys traffic lights, and does not overtake. After changing the planner, rebuild the notebook with `tools/build_carla_notebook.py`.

`carla_kaggle_check.ipynb` is the shorter check of whether CARLA 0.9.16 can run on a free Kaggle GPU at all; see `results/carla_notebook_local_check.md`.
