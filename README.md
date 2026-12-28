# Causal Multimodal Reinforcement Learning for Robust Path Planning and Control in Automated Driving System

A driving stack for simulated city traffic: a predictive planner, PPO on top of it, and a transformer that drives from camera, LiDAR and a lane map. The research question behind it:

> Can a causal method stop a driving policy from learning false shortcuts, such as "night means the left lane is blocked"?

**Where it stands:** the failure is reproduced and measured, and the drivers around it work. **The causal method itself is not built yet.** Every trained result here comes from one training seed, so read the numbers as early results.

![The planner driving through downtown traffic in CARLA](docs/media/carla_drive.gif)

*The rule-based planner in CARLA's downtown map, shown at about 3x speed. It uses car positions from the simulator, not the fusion model. [Full drive, 2.5 minutes](results/carla/drive_12.mp4).*

## Status

| Phase | What | Status |
|---|---|---|
| 1 | PPO baseline on LiDAR | Done |
| 2 | Shortcut test: does PPO fall for a false clue? | Done, one seed |
| City | Predictive planner, and PPO on top of it, in six kinds of traffic | Done, one seed |
| 3 | Camera, LiDAR and map fusion with a transformer | Done, one seed; learned by imitation, not RL |
| 4 | **Causal method** | **Not started** |
| 5 | Three or more seeds, SAC and DDPG comparison, ablations | Not started |

## Results

### Plain PPO learns a false clue

Slow cars block one lane. In training, the lighting always matched the blocked lane. In the test, only the lighting is flipped. 100 unseen roads:

| Policy | Arrived, normal light | Arrived, flipped light |
|---|---|---|
| **Learned the shortcut** | 100% | **30%** (22-40%) |
| Control, trained with random lighting | 100% | 99% (95-100%) |

In normal light the two look equally good, so ordinary testing would miss the problem. The goal of phase 4 is to bring that 30% close to the control **without** training on random lighting.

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

### CARLA

The planner alone, in CARLA 0.9.16's downtown map with about 80 cars and 30 pedestrians: **15 of 20 routes arrived**, 4 got stuck or ran out of time, 1 crashed, and no red lights were run. With 20 routes the true rate is still uncertain (53-89%). PPO and the fusion model have not been tested in CARLA.

All tables: [results](results/README.md). Every experiment, including what failed and why: [experiment log](docs/EXPERIMENTS.md).

## How it works

| Part | What it does | Code |
|---|---|---|
| Planner | Predicts where nearby cars could go; only does what stays clear of them | [`cmdrive/planner.py`](cmdrive/planner.py) |
| PPO decisions | Once a second, picks a lane and a pace for the planner | [`cmdrive/city_env.py`](cmdrive/city_env.py) |
| Fusion transformer | Mixes camera, LiDAR, lane map and own state; picks acceleration and lane. 454,000 weights | [`cmdrive/fusion.py`](cmdrive/fusion.py) |
| Shortcut test | The world with the false lighting clue | [`cmdrive/shortcut.py`](cmdrive/shortcut.py) |
| CARLA test | Runs the planner in CARLA on a free Kaggle machine | [`cmdrive/carla_city.py`](cmdrive/carla_city.py), [`carla_city_test.ipynb`](carla_city_test.ipynb) |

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
# the shortcut failure: road 6 in normal light, then flipped
.venv/bin/python -m cmdrive.watch models/phase2_fog_shortcut_s0.zip --lidar-dropout 0.5 --roads 6
```

Score a model:

```bash
.venv/bin/python -m cmdrive.eval_city models/city_ppo_s0.zip --split test --skip 50 --roads 50
.venv/bin/python -m cmdrive.eval_city models/fusion.pt:careful=3 --split test --skip 50 --roads 50 --workers 2
.venv/bin/python -m cmdrive.eval_shortcut models/phase2_fog_shortcut_s0.zip --lidar-dropout 0.5
```

What each model file is: [models](models/README.md). Training commands are in the [experiment log](docs/EXPERIMENTS.md).

## Limits

- **Simulation only. Nothing here is safe to use in a real car,** and no driver here is collision-free.
- One training seed per model. The ranges cover different roads, not different training runs.
- The best driver reads other cars' positions from the simulator. A real car would need detection and tracking.
- The lighting clue in the shortcut test is a brightness number, not a camera picture.

## Built with

[MetaDrive](https://github.com/metadriverse/metadrive), [CARLA](https://carla.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [PyTorch](https://pytorch.org).

## Licence

[MIT](LICENSE) for the code and trained models. MetaDrive, CARLA and the CARLA scenes shown in the video keep their own licences.
