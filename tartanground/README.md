# TartanGround test bed: independent evaluations of recent state-estimation and mapping methods

Each method is treated as an independent experiment with falsifiable hypotheses written before the analysis, a
ground-truth provenance table (provided / derived / estimated), ablations, failure cases and limitations. All upstream
code was run **unmodified** (commits in [`../THIRD_PARTY.md`](../THIRD_PARTY.md)); this folder contains only the
adapters, analysis, figures and write-ups.

## Data (TartanGround, simulation)
- **P0000** = HQWesternSaloon / Data_omni / P0000 (omnidirectional wheeled robot, 589 frames at 10 Hz, 111.5 m).
- **ANYmal trajectory** for SG-ODOM: Downtown / Data_anymal / P2000 (rosbags, IMU, metadata).
- Official reference geometry (global RGB and semantic clouds) for the mapping metrics.
- The dataset is **not** included. Place it under `data/raw/` (P0000), `data/official_gt/` and `data_anymal/` as
  described in `common/tg_data.py` and `common/tg_gt.py`.

## Dataset findings that affect every result
Conventions are not documented upstream, so they were measured and pinned by tests in [`00_data_audit/conventions.md`](00_data_audit/conventions.md):
pose = body NED; LiDAR x right / y forward / z up; fx = fy = 320; stereo baseline 0.25 m. The IMU is **derived from
ground truth** (noise-free gyro, roll/pitch identically 0, spiky accelerometer, 99th percentile 36 m/s^2). The LiDAR has
**16 rings** (the project page says 32). About 24 % of depth pixels are sky.

## Modules
| # | module | headline (from each module's `deliverables/evaluation.md`) |
|---|---|---|
| 00 | [data audit](00_data_audit/conventions.md) | frame conventions, IMU and LiDAR characterisation, each pinned by a test |
| 01 | [FoundationVIO](01_foundationvio/README.md) | SE(3) ATE 2.91 m, scale 1.17 (H1 refuted); without IMU ATE 4.80 m, scale 2.00: inertial contribution real but not metric |
| 04 | [DRS-VPT](04_drs_vpt/README.md) | recall (< 5 deg, < 2 m) 69.5 % vs 99.7 % reported on KITTI; refinement 0.64 -> 0.18 m; confidence predicts error (rho -0.64) |
| 05 | [LAPS](05_laps/README.md) | F@10 cm 0.664; uncertainty sampling is dead code in the released config (threshold 980 unreachable, score <= 100); retention benefit not distinguishable from random |
| 06 | [ScaRF-SLAM](06_scarf_slam/README.md) | F1@5 cm 0.427 / 0.560 (viewed); scale-consistency step not shown to help (H1 refuted); F1 falls monotonically with pose error (H2 supported) |
| 07 | [SG-ODOM](07_sg_odom/README.md) | ATE 0.22 m (gate ON) vs 1.81 m (OFF); RPE 5 s 0.093 vs 0.281 m; 96.5 % of 801 touchdowns accepted (72 ms median delay) |
| 08 | [baselines](08_baselines/README.md) | KISS-ICP tracks (rotation 2.6 deg, ATE 4.19 m); ORB-SLAM3 stereo tracks only 66.7 % of frames |

## Layout
```
common/          dataset loader, geometry, metrics, ground truth, IMU noise model, video helpers
00_data_audit/   measured conventions + tests
01..08/          per module: README, adapter, analysis/report/video scripts, tests, deliverables/ (evaluation.md, CSV, figures)
runs/<module>/   run wrappers, configs, per-run metrics and NOTES.md (setup problems and workarounds)
```
Large raw outputs (point clouds, meshes, pickles, caches) and full-length 1080p videos are not committed; short
re-encoded demos are in [`../media/`](../media/).

Scripts under `runs/` record the absolute paths of the machine they ran on; adjust them to your checkout.

## Tests
```bash
cd tartanground && python3 -m pytest
```
With the dataset in place: 60 passed, 4 skipped, 3 expected failures (each names its blocker). Without the dataset
the data-dependent tests fail at load time.
