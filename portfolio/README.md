# Short studies on public SLAM code and data

Each folder is self-contained: scripts, raw per-item results (JSON), figures and a write-up. Every result file records
its inputs (git commit or HF revision plus SHA256, command line, library versions). Studies 1 and 3 were
pre-registered (`PREREGISTRATION.md` written before the full run); exploratory parts are marked as such.

| # | folder | question | headline (numbers from the result files) |
|---|---|---|---|
| 1 | [01_drsvpt_uncertainty](01_drsvpt_uncertainty/REPORT.md) | Does the DRS-VPT image-to-LiDAR localiser know when it is wrong? (KITTI raw) | Its Gauss-Newton covariance is too conservative on successes (median NEES 0.1-0.3) and too confident on failures (10-38). The coarse cloud confidence and the final cost flag failures with AUROC 0.94-0.96; the covariance reaches 0.61-0.70. |
| 2 | [02_spires_cc01_gt](02_spires_cc01_gt/README.md) | Can the withdrawn christ-church-01 ground truth of Oxford Spires be recovered? | Yes, as one rigid transform (59.01 deg yaw + translation). Scans then sit 3.16 cm from the TLS map, against 2.99 cm for a control sequence with accepted GT; the two half-sequence fits agree to 0.80 cm / 0.012 deg. |
| 3 | [03_imu_tilt_check](03_imu_tilt_check/REPORT.md) | Does an IMU-only tilt estimate flag odometry drift? (KITTI raw, 5 estimators) | Pre-registered result **negative** (0 of 9 evaluable cells passed): vehicle acceleration corrupts the complementary-filter tilt (pitch RMSE 4.59 deg on drive 0009). The estimator's own tilt error (GT oracle) is informative in some cells (AUROC up to 0.99). |

<p>
<img src="01_drsvpt_uncertainty/figs/fig2_cloudconf_vs_error.png" width="32%">
<img src="02_spires_cc01_gt/figs/residual_cdf.png" width="32%">
<img src="03_imu_tilt_check/figs/imu_tilt_vs_oxts.png" width="32%">
</p>

## Reproduce
```bash
# 1  (Python 3.12, torch 2.8 + CUDA; DRS-VPT at the commit in ../THIRD_PARTY.md; KITTI raw drives)
cd 01_drsvpt_uncertainty
python run.py <drive_0052_dir> <calib_dir> results/kitti_0052.json
python run.py <drive_0009_dir> <calib_dir> results/kitti_0009.json --stride 2
python analyse.py results/kitti_0052.json results/kitti_0009.json
# 2  (open3d 0.19; download data/ as listed in its README, then check data/SHA256SUMS_*.txt)
cd 02_spires_cc01_gt && python traj_check.py && python recover_gt.py --every 5
# 3  (uses the KITTI baseline outputs of ../slam_eval)
cd 03_imu_tilt_check && python tilt_check.py
```
