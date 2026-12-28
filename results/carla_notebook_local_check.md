# CARLA notebook: local check (2026-12-25)

**CARLA itself has not been run yet.** These checks ran on a Mac with a stand-in for the CARLA server, Kaggle's GPU and the downloads.
They show that the notebook's logic works, not that Kaggle can run CARLA. Speeds from the stand-in are meaningless and are left out.

| Simulated case | Expected | Result |
|---|---|---|
| Everything works | Reaches a "WORKING" verdict | Pass |
| CARLA crashes on Low graphics | Retries on Epic and succeeds | Pass |
| No GPU selected | Stops at `gpu`, skips the download | Pass |
| Vulkan cannot see the GPU, no NVIDIA package | Stops at `vulkan`, skips the download | Pass |

Also checked: valid notebook format; both CARLA 0.9.16 mirrors respond (8.3 GB); every apt package exists for Ubuntu 22.04 and 24.04.

Not tested: unpacking NVIDIA's graphics libraries, the real download, and the real CARLA server.

**Next:** run `carla_kaggle_check.ipynb` on Kaggle and save its `carla_check/report.json` here.
