# The causal camera + LiDAR model in CARLA (2026-12-30)

The lighting test from [CAMERA_CAUSAL_RESULTS.md](../CAMERA_CAUSAL_RESULTS.md), moved to CARLA 0.9.16 on a Kaggle GPU. Slow cars fill one of two motorway lanes; the model picks a lane every 3 s from camera, LiDAR and a lane map; LiDAR gives nothing on half of the decisions. In practice, night always meant the left lane was blocked. In the test, only the light is flipped. The test roads are in another town (Town05) than the practice roads (Town04).

## Final scores

Three training seeds of each model, on the 17 roads that every model finished without CARLA itself crashing (51 drives per number):

| Driver | Arrived, normal light | Arrived, flipped light | Each seed, flipped | Crashed, flipped |
|---|---|---|---|---|
| Causal, trained in MetaDrive only | 38 of 51 | 39 of 51 | 12, 12, 15 of 17 | 5 |
| Plain, trained in MetaDrive only | 48 of 51 | 9 of 51 | 2, 4, 3 of 17 | 14 |
| **Causal, after practice in CARLA** | **51 of 51** | **50 of 51** | 16, 17, 17 of 17 | 1 |
| Plain, after the same practice | 51 of 51 | **0 of 51** | 0, 0, 0 of 17 | 11 |
| Scripted driver that is told the free lane | 17 of 17 | 17 of 17 | | 0 |

- **The result from MetaDrive holds in a second, more realistic simulator.** Causal finishes 98% of the drives when the light flips; plain finishes none.
- **Ordinary testing would miss the problem here too.** In normal light both finish everything.
- **Practice makes plain worse.** It learns the false clue better: from 9 of 51 to 0 of 51.
- **It is not crash-free.** Causal seed 0 crashed once in flipped light. That drive has not been looked into yet.
- **Not compared in CARLA:** training with random light, which did about as well as causal in MetaDrive. So this does not show that the causal method is better than that.
- The 17 roads are pieces of one town's motorways and partly overlap, so they count for less than 17 separate roads.

The scores are read from the log of the run. The per-drive files are not in this repository yet.

**Practice:** 800 drives recorded in CARLA (12,786 lane choices, each drawn by day and by night), 3,000 learning steps, learning rate 0.0001, every road also mirrored. Causal and plain practise on the same drives with the same settings.

## The first practice in CARLA failed

With 320 drives, a learning rate of 0.0003 and no mirroring, causal stopped looking at the cars and always picked the right lane. It finished only where that lane was free:

| Driver after the first practice | Arrived, normal light | Arrived, flipped light |
|---|---|---|
| Causal, seed 0 | 9 of 18 | 9 of 18 |
| Causal, seed 1 | 8 of 17 | 8 of 17 |
| Plain, seed 0 | 17 of 17 | 0 of 17 |
| Plain, seed 1 | 17 of 17 | 0 of 17 |

The cause was found by repeating the practice outside CARLA on 256 of the recorded drives and scoring it on the other 64. Share of moments at which the free lane is picked:

| Practice | Steps | LiDAR on, day | LiDAR on, night | LiDAR off, day | Picks right, day |
|---|---|---|---|---|---|
| Causal seed 0, before | 0 | 76% | 72% | 58% | 51% |
| Causal seed 0, first settings | 500 | 84% | 82% | 58% | 75% |
| Causal seed 0, first settings | 3,000 | **53%** | **53%** | 55% | **100%** |
| Causal seed 0, slower learning only | 1,500 | 69% | 71% | 56% | 89% |
| Causal seed 0, mirrored roads only | 1,500 | 87% | 88% | 59% | 74% |
| **Causal seed 0, both** | 2,000 | **88%** | **89%** | 58% | 65% |
| **Causal seed 1, both** | 1,500 | **93%** | **92%** | 59% | 55% |
| **Causal seed 2, both** | 1,500 | **91%** | **91%** | 58% | 62% |
| Random light instead of causal, from causal seed 0 | 1,500 | 72% | 78% | 54% | 53% |
| Plain seed 0, both | 1,500 | 51% | 55% | 48% | 20% |

- Mirroring does most of the repair. Learning three times more slowly alone does not prevent the collapse, but it reduces the lean to the right.
- **Without LiDAR every version was close to guessing** (48-59%), so the camera was hardly used. This was measured with 256 practice drives and not repeated for the final models. They can still finish because LiDAR comes back on other decisions.

## Two-lane traffic

`carla_traffic.ipynb` drives and films the same models, without further training, with slow cars in both lanes: each in a random lane, 25-40 m apart. Every road is driven by day and by night. [Film of one night drive](causal_two_lane_night.mp4).

| Driver | LiDAR | Arrived | Crashed | Ran out of time | Cars passed per drive |
|---|---|---|---|---|---|
| Causal, seeds 0, 1, 2 | Working | 34 of 34, 32 of 32, 32 of 32 | 0 | 0 | 4.2, 4.5, 4.3 |
| Causal, seeds 0, 1, 2 | Out half the time | 32 of 32 each | 0 | 0 | 4.0, 4.1, 4.0 |
| Plain, seeds 0, 1, 2 | Working | 5, 8, 7 of 32 | 7, 2, 1 | 20, 22, 24 | 1.7, 2.1, 1.7 |
| Simple LiDAR rule | Working | 34 of 34 | 0 | 0 | 4.5 |

- **The simple rule does equally well,** so this traffic does not need a learned driver.
- Plain and the rule were not tested with LiDAR cutting out.
- Roads 10, 11, 16 and 19 of 20 are left out because CARLA itself crashed there. Causal seed 0 and the rule had finished road 16 with LiDAR working before it was dropped, which gives them 34 drives.

## Simplifications

- The slow cars are moved along their lane at a steady speed and do not react to our car.
- Only LiDAR points on cars are kept, as in MetaDrive.
- Steering and braking are hand-written; the model only picks the lane. The brakes keep a working LiDAR.
