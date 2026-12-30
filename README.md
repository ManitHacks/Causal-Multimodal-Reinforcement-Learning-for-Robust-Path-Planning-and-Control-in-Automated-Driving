# Causal Multimodal Reinforcement Learning for Robust Path Planning and Control in Automated Driving System

A driving stack for simulated city traffic: a predictive planner, PPO on top of it, and a transformer that drives from camera, LiDAR and a lane map. The research question behind it:

> Can a causal method stop a driving policy from learning false shortcuts, such as "night means the left lane is blocked"?

**Where it stands:** in a controlled test, yes, even when the clue is mixed into a camera picture and cannot simply be removed. When the lighting flips, a plain camera + LiDAR driver falls from 100% of drives finished to 21%, and the causal version stays at 99%, over three training seeds. The usual brightness fixes do not help (16%). **Training with random lighting does about as well as the causal method (98%),** so the method is shown to work, not to be better than that. **It also holds in CARLA,** after practice there: causal finishes 50 of 51 drives in flipped light, plain none. The city and fusion results come from one training seed each.

![The planner driving through downtown traffic in CARLA](docs/media/carla_drive.gif)

*The rule-based planner in CARLA's downtown map, shown at about 3x speed. It uses car positions from the simulator, not the fusion model. [Full drive, 2.5 minutes](results/carla/drive_12.mp4).*

## Status

| Phase | What | Status |
|---|---|---|
| 1 | PPO baseline on LiDAR | Done |
| 2 | Shortcut test: does PPO fall for a false clue? | Done, repeated with three seeds in phase 4 |
| City | Predictive planner, and PPO on top of it, in six kinds of traffic | Done, one seed |
| 3 | Camera, LiDAR and map fusion with a transformer | Done, one seed; learned by imitation, not RL |
| 4 | **Causal method**, false clue as a number | Done, three seeds |
| 4b | **Causal method on camera + LiDAR**, false clue inside the picture | Done, three seeds; learned from recorded drives (offline RL) |
| 4c | The causal camera + LiDAR model in CARLA | Done, three seeds; random-light training not compared there |
| 4d | The same models with slow cars in both lanes | Done, three seeds; a simple LiDAR rule does equally well |
| 5 | More seeds for the city and fusion drivers, SAC and DDPG comparison | Not started |

## Results

### Causal learning from camera and LiDAR

Slow cars block one lane. In training, the lighting always matched the blocked lane: night meant left, day meant right. The camera shows both the lighting and the cars, so there is no single input to remove, and LiDAR gives nothing on half of the decisions. In the test, only the lighting is flipped. 100 unseen roads, three training seeds each:

| Driver | Arrived, normal light | Arrived, flipped light | Each seed, flipped |
|---|---|---|---|
| Plain, camera + LiDAR | 100% | **21%** | 13%, 27%, 24% |
| Usual fixes: even out and vary brightness | 100% | 16% | 15%, 20%, 12% |
| **Causal, camera + LiDAR** | 100% | **99%** | 100%, 99%, 99% |
| Causal, camera only | 100% | 99% | 100%, 99%, 99% |
| Trained with random light | 99% | 98% | 99%, 97%, 97% |
| LiDAR only | 90% | 90% | 89%, 89%, 93% |
| No camera or LiDAR (sanity check) | 63% | 63% | 65%, 61%, 63% |

With LiDAR lost for the whole drive, in flipped light:

| Driver | Arrived |
|---|---|
| Trained with random light | 98% |
| **Causal, camera + LiDAR** | 96% |
| LiDAR only | 65% |

- **The causal method works on pictures.** It finishes 78 points more drives than plain training in flipped light (95% range 68 to 88).
- **It is not shown to be better than random-light training** (+1.7 points, -0.7 to +4.7). Both need pictures in which the light does not follow the blocked lane. A simulator can draw those; real recordings may not have them.
- **The camera is what matters here.** Camera only does as well as camera + LiDAR. Adding the camera to LiDAR gains 9 points, and 31 when LiDAR is lost.
- **2 of the 300 flipped drives failed,** one crash and one timeout. Both began with a near-tie between the lanes, in a policy with no memory.

Details: [camera results](results/CAMERA_CAUSAL_RESULTS.md).

### The same method with the clue as a single number

The first test, with PPO. The lighting is one brightness number and the LiDAR input is the distance to the nearest car in each lane. Again 100 unseen roads and three training seeds:

| Driver | Arrived, normal light | Arrived, flipped light | Each seed, flipped |
|---|---|---|---|
| Plain PPO | 98% | **36%** | 29%, 31%, 49% |
| **Causal PPO** | 99% | **99%** | 98%, 98%, 100% |
| Light hidden by hand | 100% | 100% | 100%, 99%, 100% |
| Trained with random light | 100% | 100% | 100%, 100%, 100% |

- **Ordinary testing would miss the problem.** In normal light all four look equally good.
- **The method finds the false clue itself.** It changes one thing at a time in the simulator and keeps track of what alters the outcome. Lighting altered none of 80 drives; moving the slow cars altered 35.
- **It is not better than the simple fixes here.** Hiding the light, or training with random light, does as well. That is why the camera test above was built.
- **One of its two parts did all the work.** The training penalty alone gives the same result as the penalty plus the decision-time adjustment.
- **It is not crash-free:** 4 crashes in 300 drives. All come from forgetting a lane change when LiDAR drops out halfway, not from the lighting.

Details: [causal results](results/CAUSAL_RESULTS.md).

### City driving

The same 300 drives for every driver: 50 unseen roads in each of six kinds of traffic, 30 km/h limit. Ranges are 95%.

| Driver | Knows other cars from | Arrived | Crashed | Left the road | Jam or timeout |
|---|---|---|---|---|---|
| **PPO decisions + planner** | Simulator, exact | **86%** (81-89%) | **5%** | 0% | 10% |
| The same, imperfect sensing | Simulator, with errors | 86% (82-89%) | 3% | 0% | 11% |
| Planner alone | Simulator, exact | 81% (76-85%) | 6% | 0% | 13% |
| **Fusion transformer** | Camera + LiDAR | 75% (69-79%) | 11% | 0% | 14% |
| The same model type, no camera | LiDAR | 72% (67-77%) | 9% | 0% | 19% |
| The same model type, no LiDAR | Camera | 47% (41-53%) | 20% | 0% | 33% |
| Pure pursuit | LiDAR | 51% (45-56%) | 22% | 17% | 10% |
| PPO steering + rule-based braking | LiDAR | 42% (37-48%) | 22% | 25% | 11% |

- **The planner made the biggest difference.** PPO's gain over it was not clearly beyond chance for crashes.
- **The camera adds little we can measure.** Fusion against LiDAR alone is within chance. These roads have no traffic lights, signs or pedestrians, where a camera should matter most.
- **Fusion is worse than the planner that taught it,** by 6 points for arriving and 5 for crashing.
- All drivers except PPO steering follow the lane with a hand-written controller.

### The causal camera + LiDAR model in CARLA

The same lighting test on a CARLA motorway, in a town that was not used for practice. 17 roads and three training seeds, so 51 drives per number:

| Driver | Arrived, normal light | Arrived, flipped light | Each seed, flipped |
|---|---|---|---|
| Causal, trained in MetaDrive only | 38 of 51 | 39 of 51 | 12, 12, 15 of 17 |
| Plain, trained in MetaDrive only | 48 of 51 | 9 of 51 | 2, 4, 3 of 17 |
| **Causal, after practice in CARLA** | **51 of 51** | **50 of 51** | 16, 17, 17 of 17 |
| Plain, after the same practice | 51 of 51 | **0 of 51** | 0, 0, 0 of 17 |

- **The method holds in a second, more realistic simulator.** In normal light the two look equally good; when the light flips, plain finishes nothing.
- **Causal needed practice in CARLA.** Straight from MetaDrive it finished about three in four drives.
- **The first practice failed:** causal ended up always picking the right lane. Practising on mirrored roads as well, and learning more slowly, fixed it.
- **Still open:** one crash in the 51 flipped drives and no comparison with random-light training in CARLA.

**With slow cars in both lanes**, the same models were tested without further training:

![The causal camera + LiDAR model passing slow cars at night in CARLA](docs/media/carla_causal_night.gif)

*The causal model (seed 0) at night, shown at 3x speed and brightened. It passes one car on its left, changes lane, then passes the others on its right. [Full drive, 44 seconds](results/carla/causal_two_lane_night.mp4).*

| Driver | LiDAR | Arrived | Crashed |
|---|---|---|---|
| Causal | Working | 98 of 98 | 0 |
| Causal | Out half the time | 96 of 96 | 0 |
| Plain | Working | 20 of 96 | 10 |
| Simple LiDAR rule | Working | 34 of 34 | 0 |

This traffic is light, with cars 25-40 m apart, and the simple rule passes it too. So it shows that causal copes with traffic it never practised in, not that learning is needed there.

Details: [CARLA lighting test](results/carla/CARLA_CAUSAL_RESULTS.md).

### City driving in CARLA

The planner alone, in CARLA 0.9.16's downtown map with about 80 cars and 30 pedestrians: **15 of 20 routes arrived**, 4 got stuck or ran out of time, 1 crashed, and no red lights were run. With 20 routes the true rate is still uncertain (53-89%). PPO and the city fusion model have not been tested in CARLA.

All tables: [results](results/README.md). Every experiment, including what failed and why: [experiment log](docs/EXPERIMENTS.md).

## How it works

| Part | What it does | Code |
|---|---|---|
| Planner | Predicts where nearby cars could go; only does what stays clear of them | [`cmdrive/planner.py`](cmdrive/planner.py) |
| PPO decisions | Once a second, picks a lane and a pace for the planner | [`cmdrive/city_env.py`](cmdrive/city_env.py) |
| Fusion transformer | Mixes camera, LiDAR, lane map and own state; picks acceleration and lane. 454,000 weights | [`cmdrive/fusion.py`](cmdrive/fusion.py) |
| Shortcut test | The world with the false lighting clue | [`cmdrive/shortcut.py`](cmdrive/shortcut.py) |
| Causal method | Finds inputs that cause nothing, then trains PPO to make the same choice whatever they say | [`cmdrive/causal.py`](cmdrive/causal.py) |
| Causal camera + LiDAR | The same idea on pictures: the lane choice may not change when only the lighting of the picture does | [`cmdrive/camera_causal.py`](cmdrive/camera_causal.py) |
| Learning the lane choice | The model and its training from recorded drives, shared by MetaDrive and CARLA | [`cmdrive/lane_choice.py`](cmdrive/lane_choice.py) |
| CARLA lighting test | Drives, records, practises and films the causal model in CARLA | [`cmdrive/carla_causal.py`](cmdrive/carla_causal.py), [`carla_causal.ipynb`](carla_causal.ipynb), [`carla_traffic.ipynb`](carla_traffic.ipynb) |
| CARLA city test | Runs the planner in CARLA on a free Kaggle machine | [`cmdrive/carla_city.py`](cmdrive/carla_city.py), [`carla_city_test.ipynb`](carla_city_test.ipynb) |

The fusion model learns by imitation: the planner drives and the model copies it, then the model drives while the planner notes what it would have done (DAgger).

## Setup

Built and run on an Apple Silicon Mac with 8 GB of memory, using [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m metadrive.pull_asset
.venv/bin/python -m pytest
```

## Try the trained models

Watch in MetaDrive's 3D window:

```bash
# the best driver in heavy traffic
.venv/bin/python -m cmdrive.watch_city models/city_ppo_s0.zip --scenario heavy --roads 60 92
# the shortcut failure: road 6 in normal light, then flipped; then the causal driver on the same road
.venv/bin/python -m cmdrive.watch models/phase2_fog_shortcut_s0.zip --lidar-dropout 0.5 --roads 6
.venv/bin/python -m cmdrive.watch models/phase4_causal_s0.zip --lidar-dropout 0.5 --roads 6
```

Score a model:

```bash
.venv/bin/python -m cmdrive.eval_city models/city_ppo_s0.zip --split test --skip 50 --roads 50
.venv/bin/python -m cmdrive.eval_city models/fusion.pt:careful=3 --split test --skip 50 --roads 50 --workers 2
.venv/bin/python -m cmdrive.eval_shortcut models/phase4_causal_s0.zip --lidar-dropout 0.5
.venv/bin/python -m cmdrive.camera_causal test models/camera_causal_s0.pt --split camera_test --roads 20
```

What each model file is: [models](models/README.md). Training commands are in the [experiment log](docs/EXPERIMENTS.md).

## Limits

- **Simulation only. Nothing here is safe to use in a real car,** and no driver here is collision-free.
- Three training seeds for the causal comparisons, one for everything else. Ranges in the city table cover different roads, not different training runs.
- The best driver reads other cars' positions from the simulator. A real car would need detection and tracking.
- The causal tests are narrow: two lanes, slow cars in one of them, one false clue, two kinds of light. The car only picks a lane every 3 seconds; steering and braking are hand-written, and the brakes keep a working LiDAR.
- In CARLA the slow cars move at a steady speed and do not react, and LiDAR only reports points on cars.
- The causal method needs a simulator that can change one thing at a time and draw the same moment in another light.
- "Causal", "camera + LiDAR" and "reinforcement learning" come together only in that lane-choice test, not yet in the city driver.

## Built with

[MetaDrive](https://github.com/metadriverse/metadrive), [CARLA](https://carla.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [PyTorch](https://pytorch.org).

## Licence

[MIT](LICENSE) for the code and trained models. MetaDrive, CARLA and the CARLA scenes shown in the video keep their own licences.
