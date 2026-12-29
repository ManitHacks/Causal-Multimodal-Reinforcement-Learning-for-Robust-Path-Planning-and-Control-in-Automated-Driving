# Trained models

The `phase4` and `camera` models come in three training seeds (`s0`, `s1`, `s2`); every other model has **one**. Scores are on unseen MetaDrive roads with a 30 km/h limit. The tests differ in difficulty, so compare scores only within the same test.

| File | What it does | Score |
|---|---|---|
| `city_ppo_s0.zip` | **Best driver.** PPO picks lane and pace; the planner carries out what is safe | 86% arrived, 5% crashed (300 city drives) |
| `fusion.pt` | Speed and lane choice from camera, LiDAR and map. Use it as `fusion.pt:careful=3` | 75% arrived, 11% crashed (300 city drives) |
| `fusion_lidar_only.pt` | The same, without a camera | 72% arrived, 9% crashed (300 city drives) |
| `fusion_camera_only.pt` | The same, without LiDAR | 47% arrived, 20% crashed (300 city drives) |
| `camera_causal_s0.pt`, `_s1`, `_s2` | **Causal camera + LiDAR** lane choice, trained where the light always matched the blocked lane | 100% in normal light; 100%, 99%, 99% flipped (100 roads each) |
| `camera_plain_s0.pt`, `_s1`, `_s2` | The same without the causal part | 100% in normal light; **13%, 27%, 24%** flipped |
| `phase4_causal_s0.zip`, `_s1`, `_s2` | **Causal PPO** lane choice, trained where the light always matched the blocked lane | 98%, 98%, 100% in both lights (100 roads each) |
| `phase4_shortcut_s0.zip`, `_s1`, `_s2` | Plain PPO with the same training | 94%, 100%, 100% in normal light; **29%, 31%, 49%** flipped |
| `phase2_fog_shortcut_s0.zip` | PPO lane choice that learned the **false lighting clue** | 100% in normal light, **30%** when it flips (100 roads) |
| `phase2_fog_control_s0.zip` | The same, trained with random lighting | 100% normal, 99% flipped (100 roads) |
| `phase2_shortcut_s0.zip`, `phase2_control_s0.zip` | First, easier version of that test; the control also drives the busy-traffic demo | 100% in both lights (100 roads) |
| `phase2_weaving_wide_s0.zip`, `phase2_weaving_gaps_s0.zip` | Lane choice in weaving traffic. Trained with the timeout bug, so treat as unproven | 65% and 63% arrived (300 drives) |
| `ppo_lidar_run4.zip` | Best of phase 1: PPO steering on raw LiDAR, with rule-based braking | 78% arrived (100 light-traffic roads) |
| `ppo_lidar_run3.zip`, `ppo_lidar_run5.zip` | Other phase 1 runs, without rule-based braking | 58% and 48% arrived (100 light-traffic roads) |

`.zip` files are Stable-Baselines3 PPO models. `.pt` files are PyTorch checkpoints, read by `cmdrive/fusion.py`, or by `cmdrive/camera_causal.py` for the `camera` ones. Loading a `.zip` can run code stored in it, so only load ones you trust.

**Research models for simulation only. None of them is safe to use in a real car.**

```bash
.venv/bin/python -m cmdrive.eval_city models/fusion.pt:careful=3 --split test --skip 50 --roads 50 --workers 2
.venv/bin/python -m cmdrive.eval_city models/city_ppo_s0.zip --split test --skip 50 --roads 50
.venv/bin/python -m cmdrive.eval_shortcut models/phase4_causal_s0.zip --lidar-dropout 0.5
.venv/bin/python -m cmdrive.camera_causal test models/camera_causal_s0.pt --split camera_test
```
