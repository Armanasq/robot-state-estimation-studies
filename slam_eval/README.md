# KITTI raw odometry baselines: own stereo VO and LiDAR ICP against ORB-SLAM3, KISS-ICP and LIO methods

A small, reproducible odometry harness on two KITTI raw drives (2011_09_26 drive 0052: 78 frames, 8.3 m; drive 0009:
447 frames, 333 m), scored against OXTS with one shared metric function (`run_slam.metrics`).

- **Own implementations** (`run_slam.py`): stereo visual odometry (LK tracking + PnP, frame to frame) and
  point-to-plane ICP (scan-to-scan and scan-to-submap).
- **Reference methods, run here:** ORB-SLAM3 stereo (no GUI; small local patch, see `../THIRD_PARTY.md`), KISS-ICP
  1.3.0 (two variants), GenZ-ICP 0.3.2, GenZ-LIO 0.1.1, RKO-LIO 0.4.3 (pip packages), and DRS-VPT camera-to-LiDAR
  registration (`run_drsvpt.py`).
- Numbers are odometry only (ORB-SLAM3's loop closure did not fire on these drives).

## Results, drive 0009 (333 m)
Source: `results/drive_0009/comparison.json` and `results/drive_0009/lio_metrics.json`. ATE after SE(3) alignment;
drift = final position error / path length (frame-0 anchored); RPE over 10 frames as % of distance.

| method | frames | ATE SE(3) (m) | final drift (%) | RPE10 trans (%) |
|---|---|---|---|---|
| stereo VO (own, LK + PnP) | 447 | 1.29 | 3.03 | 2.66 |
| ICP point-to-plane scan2scan (own) | 443 | 0.75 | 1.07 | 2.11 |
| ICP point-to-plane scan2submap (own) | 443 | 0.32 | 1.46 | 1.90 |
| ORB-SLAM3 stereo | 447 | 1.02 | 1.58 | 2.10 |
| KISS-ICP (plain) | 443 | 0.41 | 1.32 | 1.93 |
| KISS-ICP (KITTI correction) | 443 | 0.66 | 0.92 | 2.12 |
| GenZ-ICP | 443 | 0.50 | 1.56 | 1.99 |
| RKO-LIO | 439 | 0.75 | 1.52 | 2.28 |
| GenZ-LIO | 419 (311 m) | 0.98 | 1.00 | 9.07 |

Drive 0052 (8.3 m) results are in `results/drive_0052/`. DRS-VPT on KITTI (paper protocol): recall 100 % on both
drives; median rotation / translation error 0.157 deg / 0.064 m (0009) and 0.287 deg / 0.034 m (0052)
(`results/drive_*/drsvpt_*.json`).

![comparison](figures/comparison_drive_0009.png)

Video (ORB-SLAM3 features, LiDAR projection and all trajectories on drive 0009):
[`../media/kitti_0009_orbslam3_kissicp.mp4`](../media/kitti_0009_orbslam3_kissicp.mp4)

## Limits
Two drives, one run per method. GenZ-LIO returned poses for 419 of 447 frames (311 m); `lio_metrics.json` re-scores
ORB-SLAM3 and KISS-ICP on the same frames for a like-for-like comparison.

## Run
```bash
python3 -I run_slam.py <drive_dir> <calib_dir> <out_dir>      # own VO + ICP
.venv_kiss/bin/python run_kiss.py <drive_dir> <out_dir>      # KISS-ICP (pip kiss-icp==1.3.0)
python3 prep_orb_seq.py <drive_dir> <seq_dir> <KITTI03.yaml>  # then ORB-SLAM3 stereo_kitti
python3 compare.py <drive_dir> <calib_dir> <out_dir>          # one metric function for all methods
.venv_lio/bin/python adv_lio_run.py <drive_dir> <calib_dir> <out_dir> genz_icp|genz_lio|rko_lio
python3 viz_summary.py <calib_dir> <out_html>                 # interactive report
```
`adv/orb_dump.cc` is a small tool that links ORB-SLAM3 to dump per-frame features and map points for the videos.
KITTI data are not included (download from the KITTI raw page).
