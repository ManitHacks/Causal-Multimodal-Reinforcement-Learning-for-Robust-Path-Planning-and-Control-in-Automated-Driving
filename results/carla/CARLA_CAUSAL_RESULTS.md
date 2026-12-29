# The causal camera + LiDAR model in CARLA (work in progress, 2026-12-29)

The lighting test from [CAMERA_CAUSAL_RESULTS.md](../CAMERA_CAUSAL_RESULTS.md), moved to CARLA 0.9.16 on a Kaggle GPU. Slow cars fill one of two motorway lanes; the model picks a lane every 3 s from camera, LiDAR and a lane map; LiDAR gives nothing on half of the decisions. Only the light is flipped. The test roads are in another town (Town05) than the practice roads (Town04).

**There is no final score yet.** The run with the corrected practice (part 3) has not been done in CARLA.

## 1. Trained in MetaDrive only, no practice in CARLA

| Driver | Arrived, normal light | Arrived, flipped light | Crashed, flipped |
|---|---|---|---|
| Causal, seed 0 | 18 of 19 | 11 of 18 | 3 |
| Causal, seed 1 | 12 of 17 | 12 of 17 | 1 |
| Plain, seed 0 | 17 of 18 | **2 of 18** | 6 |
| Scripted driver that is told the free lane | 20 of 20 | 20 of 20 | 0 |

- Plain training fails here in the same way as in MetaDrive: it follows the light.
- Causal does much better than plain in flipped light, but far worse than its 99% in MetaDrive. Always picking the same lane would finish about half of these roads, so 11 of 18 is a weak score.
- The counts differ because roads on which CARLA itself crashed are left out.
- An earlier run on a slightly different set of 20 roads gave causal seed 2 11 of 20 in normal light and 17 of 20 flipped (2 crashes).
- Read from the log of the run. The per-drive files are not in this repository yet.

## 2. First practice in CARLA: it made causal worse

Both models then practised on 320 recorded drives (3,000 steps, learning rate 0.0003).

| Driver after this practice | Arrived, normal light | Arrived, flipped light | Crashed, flipped |
|---|---|---|---|
| Causal, seed 0 | 9 of 18 | 9 of 18 | 0 |
| Plain, seed 0 | 17 of 17 | 0 of 17 | 6 |

Causal had stopped looking at the cars and always picked the right lane, so it finished only where that lane was free. An earlier run gave the same picture: exactly 10 of 20 in both lights, for two seeds.

## 3. The cause, and a correction checked on recordings

The practice was repeated outside CARLA on 256 of the recorded drives and scored on the other 64. These come from the same town, so this is easier than the real test. Share of moments at which the free lane is picked:

| Practice | Steps | LiDAR on, day | LiDAR on, night | LiDAR off, day | Picks right, day |
|---|---|---|---|---|---|
| Causal seed 0, before | 0 | 76% | 72% | 58% | 51% |
| Causal seed 0, as in part 2 | 500 | 84% | 82% | 58% | 75% |
| Causal seed 0, as in part 2 | 3,000 | **53%** | **53%** | 55% | **100%** |
| Causal seed 0, slower learning only | 1,500 | 69% | 71% | 56% | 89% |
| Causal seed 0, mirrored roads only | 1,500 | 87% | 88% | 59% | 74% |
| **Causal seed 0, both** | 2,000 | **88%** | **89%** | 58% | 65% |
| **Causal seed 1, both** | 1,500 | **93%** | **92%** | 59% | 55% |
| **Causal seed 2, both** | 1,500 | **91%** | **91%** | 58% | 62% |
| Random light instead of causal, from causal seed 0 | 1,500 | 72% | 78% | 54% | 53% |
| Plain seed 0, both | 1,500 | 51% | 55% | 48% | 20% |

- With the old settings causal improves for about 500 steps and then collapses onto one lane.
- Practising on a mirrored copy of every road as well does most of the repair. Learning three times more slowly (0.0001) alone does not prevent the collapse, but it reduces the lean to the right.
- **Without LiDAR every version is close to guessing** (48-59%). The camera is hardly used in CARLA yet.

The next run uses both changes, for causal and plain alike, and 800 practice drives.

## Simplifications

- The slow cars are moved along their lane at a steady speed and do not react to our car.
- Only LiDAR points on cars are kept, as in MetaDrive.
- Steering and braking are hand-written; the model only picks the lane.
- Test roads are pieces of one motorway and partly overlap.
