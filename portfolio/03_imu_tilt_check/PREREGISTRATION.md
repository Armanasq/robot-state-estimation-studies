# Pre-registration: IMU-only tilt as a drift flag for odometry (written 2026-11-27 15:12 +03:30, before any result)

Question: can an IMU-only roll/pitch estimate, compared with the roll/pitch implied by an odometry/SLAM trajectory,
flag the windows in which that estimator is drifting?

## What I had seen before writing this
- Data layout, OXTS field order, frame counts (0052: 78 frames, 0009: 447 frames; 0009 LiDAR ids 177-180 missing).
- Aggregate numbers from the older `slam_eval/out/results.json` for drive 0052 (RPE over 10 frames, %: stereo VO 12.9,
  ICP scan2scan 33.9, ICP scan2submap 10.7) and that the 0052 GT path is 8.3 m in 7.8 s (car nearly crawling),
  0009 path 332.9 m. No per-window errors, no tilt signals, nothing from this study.
- One OXTS packet of 0009 (frame 0): roll 4.1 deg, ay 0.85 m/s^2, az 9.91 m/s^2, so ax/ay/az include gravity.

## Data (only KITTI raw drives on disk; no download)
KITTI raw 2011_09_26 drives 0052 and 0009 (sync), calib 2011_09_26. OXTS RT3003 packets at the synced ~10 Hz.

## Estimators (existing runs in `slam_eval/out` (0052) and `slam_eval/out2` (0009), used read-only)
ORB-SLAM3 stereo (run r1), KISS-ICP (kitti variant: deskew + KITTI scan correction), ICP point-to-plane scan2scan,
ICP scan2submap, stereo VO (LK+PnP). = 5 estimators x 2 drives = 10 nominal cells. KISS-ICP plain is excluded in
advance (misconfigured duplicate). Camera trajectories (cam0) are moved to the velodyne frame with T_velo_cam0 as in
`slam_eval/compare.py`, then to the IMU frame with T_velo_imu (KITTI calib). Any estimator whose frame cannot be made
consistent (self-check below fails) is dropped and reported.

## Tilt
- IMU-only: complementary filter on SO(3) = Mahony with Kp only (Ki = 0), Kp = 0.5 rad/s (time constant 2 s), fixed,
  not tuned. Gyro = OXTS wx, wy, wz (body), accel = ax, ay, az (body, specific force), dt from oxts/timestamps.txt.
  No OXTS roll/pitch used after frame 0. References reported alongside: gyro-only integration and accel-only tilt.
- Initialisation (the only GT use): roll/pitch of OXTS at frame 0, shared by the IMU filter and every estimator
  (estimator tilt = R_init * R_imu0_imu(t); yaw does not affect roll/pitch).
- Euler convention: KITTI R = Rz(yaw) Ry(pitch) Rx(roll); roll = atan2(R21, R22), pitch = asin(-R20).
- Accuracy: RMSE of roll and pitch vs OXTS, per drive, for the three IMU-only variants.
- Self-checks (assert): GT velodyne poses passed through the estimator pipeline reproduce OXTS roll/pitch
  (< 1e-6 rad); my OXTS-to-pose code matches `slam_eval/outX/gt_vel.npy` (< 1e-6 m).

## Error label
Window w = 10 frames (1 s), stride 1, both endpoints must have an estimator pose. RPE_t(i) = |trans(inv(dG) dE)|,
dG, dE = relative motion over [i, i+w] in the IMU frame. d(i) = |trans(dG)|.
Drift event: RPE_t(i) > max(tau * d(i), 0.05 m). Primary tau = 2 % (KITTI-benchmark scale); also tau = 5 % and 10 %.
The 0.05 m floor keeps labels above OXTS relative-position noise and dominates on 0052 (about 1 m per window).

## Signals (evaluated per window i, using estimator and IMU tilt only)
- Primary S_abs(i) = sqrt(droll^2 + dpitch^2) at frame i+w, d = tilt_IMU - tilt_est (deg).
- Secondary S_delta(i) = |d(i+w) - d(i)| (change over the window).
- Diagnostic only (not a detector, uses GT): oracle O_abs with OXTS tilt in place of IMU tilt, to separate
  "IMU tilt too inaccurate" from "tilt error unrelated to the translational drift".

## Statistics
Per cell: base rate, AUROC (Mann-Whitney) of the signal for drift events, Spearman rho(signal, RPE_t). 95 % CI from a
moving-block bootstrap (block 20 windows, 2000 resamples, seed 0, percentile). A cell is evaluable at a threshold
only if it has >= 5 positive and >= 5 negative windows.
Negative control: circular shift of the signal series against the labels by every k in [20, N-20]; report the
median shifted AUROC and the one-sided permutation p = fraction of shifts with AUROC >= observed.

## Pre-registered criterion (primary: S_abs, tau = 2 %, the 10 nominal cells)
POSITIVE if at least 2 evaluable cells have AUROC CI lower bound > 0.6 AND shift-null p < 0.05.
NEGATIVE otherwise. All other thresholds, S_delta, oracle and the stress cells are reported, not counted.

## Optional stress (only if time; reported separately, not counted)
KISS-ICP (kitti variant settings) re-run on 0009 with random point dropout keeping 10 % and 3 % of points (seed 0),
analysed exactly as above.

## Prior expectation (my guess, U)
Weak or negative for LiDAR methods: over 1 s their tilt error is likely below the complementary filter's own error on
a car (longitudinal/centripetal acceleration biases accel tilt). Stereo VO is the most likely to show signal.
