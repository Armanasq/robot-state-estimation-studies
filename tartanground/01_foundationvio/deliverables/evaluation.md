# FoundationVIO on TartanGround P0000: evaluation

## 1. Objective
FoundationVIO (arXiv 2610.14951, github.com/ori-drs/FoundationVIO) fuses IMU preintegration with geometric-foundation-model (Depth-Anything-3, VGGT-Omega) predictions in a factor graph to recover **metric scale** for monocular dense reconstruction. This experiment tests that claim on one TartanGround trajectory and isolates the inertial contribution by ablation.

## 2. Protocol
- Data: P0000 (omnidirectional wheeled robot, environment HQWesternSaloon), left RGB at 5 Hz (295 images, every 2nd frame), IMU at 100 Hz (5880 samples), intrinsics fx = fy = 320, camera-IMU extrinsic `R_CB` (measured, `00_data_audit`). The repo's own loader accepted the exported files unchanged.
- Model: DA3-LARGE-1.1 (1.64 GB; smaller than the repo default NESTED-GIANT to fit 16 GB); VGGT-Omega; SALAD loop closure.
- Runs: full (IMU + loop closure), full odometry-only, no IMU (loop closure), no IMU (odometry-only), consumer-grade corrupted IMU (odometry; `common/tg_imu_noise.py` preset `consumer`). Each run ~1.5-2 min under the shared GPU lock.
- **Alignment: SE(3) on positions (scale fixed to 1).** Sim(3) is used only to read the scale factor (reported as scale error), never to compute ATE, because it would hide the scale error the method is meant to remove.
- Metrics: ATE (SE(3) RMSE), orientation error after the same alignment, RPE over 1 s and 2 s, scale error `|s - 1|` from the Sim(3) fit, path length ratio, reconstruction error (distance of the aligned per-frame clouds to the reference), runtime and GPU memory (repo wrapper).

## 3. Ground truth: provenance
| Quantity | Status |
|---|---|
| 6-DoF body pose per frame (`pose_lcam_front.txt`, NED) | **provided**; IMU frame = body (measured, `00_data_audit`) |
| Reference geometry | **provided**: official global RGB cloud of HQWesternSaloon, restricted to points within 12 m of the path (the observable region: a **derived subset**); same world as the poses |
| IMU | **provided but synthetic**: derived from GT (noise-free gyro, spiky accelerometer, roll/pitch identically 0): optimistic on gyro, unrealistic on accelerometer |
| Predictions (poses, clouds, scales) | **estimated**; never used as ground truth |
| Factor-graph animation | **schematic** drawn from the logged factor counts and loop-closure events of the run, not the GTSAM graph itself |

## 4. Results (SE(3) alignment)
| run | ATE SE(3) (m) | orientation err mean (deg) | RPE 1 s (m) | scale (Sim(3) fit) | path ratio | reconstruction median (m) |
|---|---|---|---|---|---|---|
| slam | 2.91 | 11.9 | 0.89 | 1.17 | 0.65 | 0.36 |
| odom | 3.93 | 19.8 | 0.89 | 1.19 | 0.67 | 0.46 |
| noimu_slam | 4.80 | 12.5 | 1.24 | 2.00 | 0.38 | 0.48 |
| noimu_odom | 5.33 | 20.0 | 1.23 | 2.07 | 0.39 | 0.51 |
| consumer_odom | 3.93 | 19.8 | 0.89 | 1.20 | 0.67 | 0.46 |

Path length of the ground truth: 109.0 m over 57.6 s.

## 5. Reading
- **Hypothesis H1** (scale within 5 % and ATE < 2 % of path) is **refuted**: with the IMU the scale error is 17 % and ATE 2.91 m (2.7 % of the path); path ratio 0.65.
- **The inertial contribution is real**: removing the IMU raises the scale factor from 1.17 to 2.00 and the SE(3) ATE from 2.91 m to 4.80 m; the path ratio falls from 0.65 to 0.38; orientation error is about the same (11.9 vs 12.5 deg), as expected since scale, not rotation, is what the IMU fixes.
- **Hypothesis H2** (accuracy degrades monotonically with IMU grade none < tactical < industrial < consumer) is **refuted at the tested level**: the consumer-grade corrupted IMU (a different `imu.csv`, verified by checksum; gyro 1e-3 rad/s/sqrt(Hz), accel 1e-2 m/s^2/sqrt(Hz) white noise + bias random walk) gives SE(3) ATE 3.930 m against 3.930 m with the clean IMU (scale 1.20 vs 1.19), i.e. no measurable effect, while removing the IMU entirely changes the scale from 1.19 to 2.07. So the IMU matters through its presence, and this ablation is **uninformative about IMU quality**: the injected noise (accelerometer 0.1 m/s^2 white noise) is far below the dataset's own accelerometer spikes (99th percentile 36 m/s^2, `00_data_audit`), which already dominate the error budget. A coarser noise preset, or a de-spiked accelerometer, would be needed to find where FoundationVIO breaks (untested).
- Loop closure helps (3.93 m to 2.91 m) but does not cure the scale error.
- Scale is under-estimated early: the per-batch step-length ratio is below 1 in the first batches (Fig. 3). Spearman correlation of the absolute scale error with motion excitation in the batch (Fig. 5): IMU |a| std rho = +0.07 (p = 0.70), true speed rho = +0.23, yaw rate rho = +0.63: a significant relation on 32 batches (indicative only).
- Reconstruction before vs after inertial fusion (Fig. 6, `before_after_fusion.csv`): median distance to the reference falls from 1.03 m to 0.36 m (median over 6 batches).

## 6. Assumptions and limitations
- One trajectory, one run per configuration (no seeds): differences of tens of centimetres between configurations are indicative; the factor-of-two scale difference with and without IMU is not.
- The IMU is synthetic: results for the consumer-grade variant depend on the injected noise model, which is an assumption (`tg_imu_noise.PRESETS`).
- A smaller DA3 variant than the paper's default was used (memory); quality may be below the published setting.
- The repo drops the last partial batch (6 of 295 images get no pose).
- The orientation error uses the same SE(3) alignment as the positions (a global rotation fit), so it contains the yaw-alignment uncertainty of a 58 s sequence.
- `results.rrd` (Rerun) was not produced: the SDK is not installed here and was not downloaded.
