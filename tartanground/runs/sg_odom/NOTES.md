# SG-ODOM on TartanGround ANYmal, Downtown / P2000 -- honest log

Date 2026-11-27. Everything below was measured here unless tagged otherwise.

## 1. Data (downloaded: rosbags, imu, metadata only)
```
cd tartanground/data_anymal/Downtown_P2000
curl -sL -C - -o {imu,metadata,rosbags}.zip https://huggingface.co/datasets/theairlabcmu/TartanGround/resolve/main/Downtown/Data_anymal/P2000/{..}.zip
python3 -I -c "zipfile.extractall" -> imu/ metadata/ rosbags/   (521 MB bag, 10.8 MB imu, 2.8 MB metadata)
```
The "rosbag" is a **ROS 1** bag (`#ROSBAG V2.0`), `rosbags/P2000.bag`, 129.4 s, 552 047 messages. Read with pure-python `rosbags` 0.11.10
(`pip install rosbags` into `envs/sgodom_py`, a venv with system site packages).

### Bag topics (exact)
| topic | type | n | rate |
|---|---|---|---|
| /state_estimator/anymal_state | anymal_msgs/AnymalState | 51763 | 400 Hz |
| /state_estimator/anymal_state_throttle, _throttle_op | anymal_msgs/AnymalState | 2587 / 2588 | 20 Hz |
| /state_estimator/joint_states | any_msgs/ExtendedJointState | 51743 | 400 Hz |
| /state_estimator/actuator_readings | series_elastic_actuator_msgs/SeActuatorReadings | 51761 | 400 Hz |
| /state_estimator/contact_force_{lf,rf,lh,rh}_foot | geometry_msgs/WrenchStamped | ~51758 each | 400 Hz |
| /state_estimator/pose_in_odom, /twist | PoseWithCovarianceStamped, TwistWithCovarianceStamped | ~51726 | 400 Hz |
| /tf (2 publishers), /tf_static (4) | tf2_msgs/TFMessage | 42112 + 21040, 1 each | 325 + 163 Hz |
| /path, /local_path | nav_msgs/Path | 126 | 1 Hz |
| /path_planning_and_following/twist | geometry_msgs/TwistStamped | 12535 | 97 Hz |

**No sensor_msgs/Imu in the bag.** The IMU is only in `imu.zip` (100 Hz).
AnymalState carries (per message): `pose` (odom, z-up), `twist` (base frame), `joints` = names/position/velocity/acceleration/**effort** for
LF/RF/LH/RH x HAA/HFE/KFE, `contacts[4]` (name LF_FOOT.., `state` 0 open/1 closed/2 slipping, `wrench` force/torque, `position` in odom, normal).
`/tf_static` holds the full link tree (81 frames: base_inertia, imu_link, LF_HIP/THIGH/SHANK/FOOT .., sensor frames) -> kinematic info for visualisation.
No URDF file in the download.

### imu.zip (10.8 MB) and metadata.zip (2.8 MB)
* `imu/imu/`: `imu_time` (100 Hz, 0..129.19 s), `gyro`, `acc` (specific force, includes gravity), `acc_nograv(_body)`, `vel_body`, `vel_global`, `pos_global`, `ori_global` (euler), `cam_time`, `parameter.yaml` (imu_fps 100, img_fps 10).
  Frame = body NED/FRD (z down: acc z = -9.8 at rest). **No noise or bias**, and it is a *derived* signal: its roll/pitch rates are about half the amplitude of the 400 Hz
  AnymalState twist (rms 0.063 vs 0.133 rad/s about x; corr x 0.42, y 0.70, z 0.99 after best lag) i.e. it misses part of the gait-induced base motion; vertical accel std 0.72 vs 1.8 m/s^2 from the 400 Hz state.
* `metadata/`: 12 `pose_*.txt` camera poses (10 Hz, 1293 rows, `tx ty tz qx qy qz qw`, NED world, camera at the base origin), `P2000_metadata.json` (Anymal_path_tracking, 1293 poses, 142.8 m), `collection_config.yaml`.
* **Ground truth** = `metadata/pose_lcam_front.txt`. Verified equal to the bag's `AnymalState.pose` after the NED->z-up flip: position 3.8 mm mean / 11 mm max (clock offset fitted below), orientation 0.045 deg mean / 0.33 deg max
  (`R_gt = Rx(pi) R_meta Rx(pi)`). So the AnymalState pose/twist in the bag are simulator ground truth, not a drifting onboard estimate.
* Clock: IMU/GT clock (0 at first sample) = bag header-stamp clock - 16.92 s (grid search on position, 5 ms step; gyro-z lag 16.92 s).

## 2. What SG-ODOM expects vs what the bag has (repo read: README, config/anymal_legged_estimator.yaml, AnymalContactAdapter.cpp, JointTorqueGrfEstimator.cpp, StabilityGatedContactClassifier.cpp, LeggedEstimatorRos2Node.cpp, LeggedEstimatorCore.h)
| SG-ODOM input (ANYmal) | bag / dataset | status |
|---|---|---|
| `/anymal/imu` sensor_msgs/Imu | **not in the bag**; `imu.zip` 100 Hz (synthetic, FRD) | built here: `prepare_imu.py` (FRD->FLU, stamps +16.92). Alt. stream reconstructed from the 400 Hz state (gyro = twist.angular, f = R^T(a+g)) |
| `/anymal/state_estimator/anymal_state` anymal_msgs/AnymalState | `/state_estimator/anymal_state` (ROS 1 type, 400 Hz), same fields | re-published by `play_replay.py` (only field-name change friction_coefficient) |
| joint positions/velocities/**efforts** (HAA/HFE/KFE x LF,RF,LH,RH) | `AnymalState.joints` | present |
| foot contact states, wrench, position | `AnymalState.contacts[LF_FOOT..]`: state 0/1/2, wrench, odom position | present (sim contact model; 25% of samples are state 2 = slipping, treated as contact by the repo config `anymal_slipping_is_contact`) |
| base pose (used for FK frame and RNEA gravity term) | `AnymalState.pose` = ground truth | present (see caveat 1) |
| ANYmal-D kinematics (hard-coded in the repo) | bag contact positions vs repo FK: 1.1-1.4 cm mean, 5 cm max | consistent (sim robot = ANYmal D geometry) |
| URDF | none in the download; `/tf_static` link tree (81 frames, imu_link, foot frames) saved to viz/common/robot_frames.json; repo URDF copied as viz/common/anymal_sg_odom.urdf | -- |

**Gating switch**: ROS param `conversion.anymal_contact_classifier` = `stability_gate` (default, ON: GRF reconstructed from joint torques with J^T and pinocchio RNEA, windowed-dwell classifier,
params `anymal_contact_force_on/off/max_force_delta/on_samples/...`) or `state` (OFF: the robot-provided `contacts[].state`, any non-open state = contact). Event logic (touchdown triggered + 0.1 s timeout) is identical in both.
Estimator: `invariant_ekf` (the only variant run; fixed-lag smoother not run).

## 3. Build (no sudo, all under tartanground/third_party)
```
# ROS 2 humble from /opt/ros/humble; env in third_party/sg_odom_ws/env.sh (puts /usr/bin python first)
git clone --depth 1 https://github.com/ori-drs/SG-ODOM third_party/SG-ODOM            # repo unmodified
git clone --depth 1 -b develop https://github.com/borglab/gtsam third_party/gtsam_src   # commit 93859425e (4.3.2)
cmake gtsam_src -DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=third_party/gtsam_install && make -j16 install
cd third_party/sg_odom_deps; apt-get download ros-humble-pinocchio ros-humble-eigenpy ros-humble-coal; dpkg -x *.deb .   # 61 MB, local prefix, no install
colcon build --packages-select gtsam_legged_replay_example --cmake-args -DCMAKE_BUILD_TYPE=Release -DGTSAM_DIR=... -DGTSAM_UNSTABLE_DIR=...   # ws: third_party/sg_odom_ws (symlink src/SG-ODOM)
```
Result: `LeggedEstimatorRos2Node` links GTSAM 4.3.2 + pinocchio 4.1.0, anymal support enabled.

## 4. Challenges, root cause, fix
1. **Bag is ROS 1** and has no IMU topic, topic names differ -> pure-python `rosbags`, dump to npz (`extract_bag.py`), custom rclpy publisher (`play_replay.py`) instead of `ros2 bag play`.
2. `colcon` failed with `No module named 'em'`: `/home/arman/.venv` first on PATH shadowed system python (needs empy 3.3.4) -> `env.sh` puts /usr/bin first.
3. ROS humble ships GTSAM 4.2.0, repo needs `gtsam/geometry/ExtendedPose3.h` (develop) -> built GTSAM develop locally (the repo's own Dockerfile does the same).
4. pinocchio is not installed and there is no sudo -> `apt-get download` + `dpkg -x` into a local prefix; the copied `coalTargets-none.cmake` / `pinocchioTargets-none.cmake` pointed at /opt/ros/humble/... -> sed to the local prefix (these are copies in sg_odom_deps, not the repo).
5. Player was 100x too slow: `np.load` NpzFile re-decompresses on every key access -> `dict(np.load(..))`.
6. Node never flushed its CSVs / launch could not stop it: background jobs of non-interactive shells ignore SIGINT, and `ros2 run`/`ros2 launch` wrappers do not forward it -> `set -m` in `run_one.sh` and start the node binary directly (exit code 0, CSVs written).
7. **With the repo's default config the gated run produced no trajectory** (run `I_gate_defaults_nativeinit`, full 129 s: 0 rows, 1455 contact updates executed but logging never enabled). Root cause (V, from the logs/diag): the estimator starts logging only after a packet with all 4 feet in contact; the
   sim robot stands with 97-100 N on FR/HL (total 492 N ~ 50 kg, uneven), below `anymal_contact_force_on` = 110 N, and in a trot all 4 feet are never simultaneously gated in. The robot-state classifier gets the 4-foot packet at t=0. Not a bug, a threshold tuned for the real ANYmal D loads.
8. With the native startup (`bias_recalc_at_start: true`) both classifiers are ruined (ATE 17-18 m, runs A, B): the startup 'stationary' test needs |gyro| < 0.01 rad/s but this sim robot's standing gyro is ~0.03 rad/s, so the fallback averages 101 moving samples into a gyro bias of [0.003, -0.014, 0.022] rad/s. The dataset IMU has no bias, so
   bias_recalc_at_start=false with zero manual bias is the correct setting for this data.
   -> Three comparable configurations were run (all with the unmodified repo code):
   * **P (native init)**, runs E (gate OFF) / F (gate ON): `bias_recalc_at_start:=false`, manual bias 0, gate thresholds `anymal_contact_force_on/off` 95/85 (the only gating parameter changed; chosen a priori from the 97 N standing load, not tuned on the result).
   * **Q (authors' default thresholds 110/100)**, runs D (OFF) / C (ON): `estimator.disable_full_contact_initialization:=true` for both.
   * **R**: as Q with the IMU reconstructed from the 400 Hz state, runs H (OFF) / G (ON).
9. IMU extrinsic: the repo config assumes the real ANYmal IMU mount (body_p_imu = [-0.2557,0.0026,0.0767], q = [0,1,0,0]; the sim's /tf_static imu_link has the same value) but the dataset IMU is derived from the base pose (FRD at the base origin) -> `params_anymal_tg.yaml` (the repo yaml with only body_p_imu changed to identity; stream converted to FLU).

## 5. Runs (all real-time 1x replay, rate 1.0, one trajectory, deterministic: C/D repeated bit-identical)
Command: `runs/sg_odom/run_one.sh <tag> <state|stability_gate> <dataset|reconstructed> 1` with `EXTRA="-p ..."` for the parameter changes above. Evaluation: `evaluate.py` (ATE after SE(3) Umeyama, no scale; RPE over 1 s / 5 s with 10 Hz GT, translation error of the relative motion in the body frame, rotation geodesic), `summarize.py` -> `results.md`.

| run | ATE SE3 rmse [m] | ATE 4-DoF [m] | final err [m] | RPE 1 s t [m] | RPE 1 s r [deg] | RPE 5 s t [m] | RPE 5 s r [deg] | path est/GT [m] | updates touchdown+timeout | update rate [Hz] | node CPU [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E_state_zb_ds | 1.81 | 1.81 | 3.08 | 0.067 | 0.14 | 0.281 | 0.18 | 137.2/142.7 | 795+1103 | 14.7 | 15.0 |
| F_gate95_zb_ds | 0.22 | 0.25 | 0.32 | 0.039 | 0.12 | 0.093 | 0.16 | 143.0/142.8 | 694+762 | 11.3 | 16.0 |
| C_gate_noinit_ds | 0.42 | 0.44 | 0.39 | 0.145 | 0.34 | 0.333 | 0.53 | 146.0/142.8 | 695+760 | 11.3 |  |
| D_state_noinit_ds | 1.95 | 1.96 | 3.15 | 0.171 | 0.37 | 0.496 | 0.56 | 140.5/142.7 | 795+1103 | 14.7 |  |
| G_gate_noinit_rec | 0.38 | 0.43 | 1.03 | 0.018 | 0.66 | 0.059 | 0.99 | 142.6/142.8 | 696+800 | 11.6 | 19.5 |
| H_state_noinit_rec | 1.70 | 1.71 | 2.70 | 0.054 | 0.66 | 0.260 | 0.89 | 136.4/142.8 | 796+1148 | 15.0 | 18.2 |
| A_state_ds | 17.88 | 17.89 | 43.35 | 0.086 | 1.30 | 0.439 | 6.37 | 138.0/142.7 | 795+1103 | 14.7 |  |
| B_gate95_ds | 17.28 | 17.28 | 42.39 | 0.061 | 1.29 | 0.350 | 6.34 | 145.2/142.8 | 694+762 | 11.3 |  |
| C2_gate_noinit_ds_repeat | 0.42 | 0.44 | 0.39 | 0.145 | 0.34 | 0.333 | 0.53 | 146.0/142.8 | 695+760 | 11.3 | 15.3 |
| D2_state_noinit_ds_repeat | 1.95 | 1.96 | 3.15 | 0.171 | 0.37 | 0.496 | 0.56 | 140.5/142.7 | 795+1103 | 14.7 | 13.5 |

Reading (single trajectory, 129 s, 142.8 m): gate ON vs OFF, same everything else:
* P (native init): ATE 0.22 m vs 1.81 m, RPE 5 s 0.093 vs 0.281 m (E=OFF, F=ON).
* Q (default thresholds): 0.42 vs 1.95 m (C=ON, D=OFF); R (reconstructed IMU): 0.38 vs 1.70 m (G=ON, H=OFF).
* Updates: gate ON 11.3 Hz (694 touchdown + 762 timeout) vs OFF 14.7 Hz (795 + 1103) -> 23% fewer corrections. Timing: the node processes the stream at ~12-15% of one core in real time (node CPU 15-16 s per 129 s replay, 400 Hz state + 100 Hz IMU, pinocchio GRF at every state message); the `wall_time_ms` in *_metrics.csv is replay-bound (~129-134 s), not a speed measure.
* Gate behaviour (touchdown_events.csv): 96.5% of the 801 measured touchdowns are accepted by the gate, median acceptance delay 72 ms after the robot's own contact flag (20-sample dwell = 50 ms + force settling), 28 touchdowns never pass the gate before liftoff.
  GRF from torques vs the sim contact force: mean ratio 0.95-0.97, corr 0.71-0.77 in stance (the sim force has 1-1.8 kN impact spikes that the torque-based GRF does not).
* Runs A/B (native bias startup) 17-18 m ATE: startup artefact (item 8), kept for the record.

## 6. Caveats (read before putting numbers in a video)
1. `AnymalState.pose` is simulator ground truth and SG-ODOM reads its orientation in both runs (RNEA gravity term in the gated path; body-frame foot point in the ungated path). Identical in both arms, so the on/off comparison is internally consistent, but absolute accuracy is optimistic vs a robot whose pose comes from an onboard estimator. Translation of the pose is never integrated.
2. The dataset IMU is synthetic, noise- and bias-free and smoother than the gait (see section 1); the reconstructed IMU is exact kinematics of the sim state. Neither has the impact vibrations of a real IMU. The gain from gating may differ on real data.
3. Sim contact model: contact flags open/closed/slipping come from the simulator; GRF spikes of 1-1.8 kN at touchdown (what the gate is designed to skip) are present in `contacts[].wrench`, a plausible stand-in for real impact transients (my inference).
4. One trajectory, one deterministic result; no confidence interval. The gate threshold (95/85) in P was fixed a priori but is a robot-specific parameter changed from the authors' value; Q uses the authors' value.
5. Only invariant_ekf was run. Replay was in-process ROS 2 (fastrtps, localhost), 0 dropped events ("Dropping out-of-order" count 0 in all reported runs).

## 7. Files
* out/<tag>/ : node.log, `invariant_ekf_trajectory.csv` (kind = start/imu/touchdown_contact/periodic_contact; pose of the IMU=base frame in the estimator's z-up world starting at (0,0,0.4)), `_trajectory_imu.tum`, `_metrics.csv`, `rec_diag.csv` (per state message per foot: GRF z estimate, classified contact, measured wrench z, measured state), `rec_odom.csv` (/legged_estimator/odom), metrics.json, cpu.txt, play.log.
* viz/common/ : bag_contacts.npz (measured contact state/wrench/foot position, 400 Hz), joints.npz (q, qd, effort, FK foot position and finite-difference velocity in base frame, ANYmal-D geometry), base_pose_bag.npz, gt_pose.csv (10 Hz GT, z-up), robot_frames.json (tf_static link tree + joint/contact names), anymal_sg_odom.urdf (repo URDF).
* viz/<run>/ : est_pose.csv (raw), est_pose_aligned.csv + alignment.json (SE3 to GT), gating.csv (400 Hz gating signals), update_events.csv (every accepted update: touchdown/periodic + feet used), touchdown_events.csv (every measured touchdown, accepted yes/no, delay). Runs: E,F (P), D,C (Q), H,G (R).
* plots/trajectory_xy.png, plots/gating_snapshot.png (4 s of GRF / robot flag / gated contact).
* scripts: extract_bag.py prepare_imu.py play_replay.py record_diag.py run_one.sh evaluate.py summarize.py build_viz_dump.py params_anymal_tg.yaml.
