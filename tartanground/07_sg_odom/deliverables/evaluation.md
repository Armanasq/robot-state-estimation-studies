# SG-ODOM on TartanGround ANYmal (Downtown / P2000): evaluation

## 1. Objective
SG-ODOM (arXiv 2611.20710, github.com/ori-drs/SG-ODOM) is an event-driven proprioceptive state estimator for legged robots. Its claim: contact updates taken while the support is unstable are unreliable, and a **stability gate** that accepts a foot as in contact only when its ground-reaction force (reconstructed from joint torques with J^T and RNEA) is above a threshold and steady (|dF| <= 40 N for 20 samples = 50 ms) improves the estimate over trusting the robot's own contact flag.
Observable success condition tested here: on one TartanGround ANYmal trajectory, with everything else identical, the gate ON gives a lower ATE and RPE than the gate OFF (`anymal_contact_classifier` = `stability_gate` vs `state`), and it does so by removing contact measurements taken while the foot is moving, at a small cost in updates, latency and runtime. The experiments were run before this write-up (`runs/sg_odom/NOTES.md`); this module builds the analysis, figures, videos and report from their outputs.

## 2. Protocol
- **Data**: TartanGround `Data_anymal/Downtown/P2000` (ANYmal quadruped, simulator), ROS 1 bag, 129.4 s, `AnymalState` at 400 Hz (pose, twist, 12 joint position / velocity / effort, 4 contacts with `state` 0 open / 1 closed / 2 slipping, wrench, foot position), `/tf_static` link tree (81 frames). The bag has **no IMU topic**: the 100 Hz IMU comes from `imu.zip` (synthetic, noise- and bias-free, frame converted FRD to FLU, stamps +16.92 s), or is reconstructed from the 400 Hz state (configuration R). No URDF in the download.
- **Method**: SG-ODOM, unmodified repository, built with ROS 2 humble (GTSAM 4.3.2 develop, pinocchio 4.1.0), invariant EKF only, replayed in real time through a custom rclpy publisher. Gate ON and OFF differ only in `anymal_contact_classifier`. Event logic (touchdown-triggered update + 0.1 s timeout) is identical in both arms.
- **Alignment and metrics** (`sg_analysis.py`; definitions in `metrics_definitions.csv`): ATE = RMSE of position after an SE(3) Umeyama alignment on the 10 Hz GT (scale fixed to 1); RPE over 1 s and 5 s = body-frame relative translation error (RMSE) and geodesic relative rotation error; path ratio; update rate; contact acceptance delay = time from the robot's touchdown flag to the gate's acceptance; node CPU time. Contact reliability = reference foot speed over the samples an arm treats as contact.
- **Reference foot velocity** (DERIVED): `R (v_base + w x p + dp/dt)` with the provided base twist, provided joint angles and the FK foot position `p`; in a true stance it is ~0. The same expression with the arm's own estimated base velocity gives the *estimated* foot velocity.
- The gate decisions were re-implemented in python (`sg_analysis.gate_internals`) to expose the stability measure and dwell counter; it reproduces the recorded C++ classifier output on 100 % of the 400 Hz samples of runs F, C and G (checked in `sg_analysis.py main`).

## 3. Ground truth and input provenance
| Quantity | Status | Note |
|---|---|---|
| Base trajectory 6-DoF (`metadata/pose_lcam_front.txt`, 10 Hz) | **PROVIDED** (simulator pose) | equals the bag `AnymalState.pose` to 4 mm / 0.05 deg. **The node also reads this orientation in both arms** (RNEA gravity term in the gated path, body-frame foot point in the ungated path), so absolute accuracy is optimistic; the ON/OFF comparison is internally consistent. Translation of the pose is never integrated. |
| Base twist (400 Hz) | **PROVIDED** (simulator) | used only for the reference foot velocity and velocity comparison |
| Contact `state` (0/1/2), contact wrench, contact foot position | **PROVIDED** simulator measurements | **There is no annotated ground-truth contact label.** "True contact" in this report means: the robot's reported flag AND a foot whose provided-kinematics speed is small (< 0.1 m/s); no independent contact truth exists. The `slipping` flag is not diagnostic here: the reference foot speed is 0.026 m/s in accepted slipping-flag samples against 0.020 m/s in closed-flag ones. |
| Joint position / velocity / effort | **PROVIDED** (400 Hz) | |
| Foot positions | **PROVIDED** in the state message (odom frame); the schematic FK matches them to 12.3 mm (Fig. 8) | |
| Robot link geometry | **DERIVED**: `/tf_static` offsets (HAA, HFE, KFE, foot, body faces) + joint angles | **No URDF and no mesh**: the robot in the videos is a schematic (box body, three tubes per leg) from those transforms. The body extents (width, height) are chosen, not measured. |
| Foot velocity (reference) | **DERIVED** | see section 2 |
| IMU | **PROVIDED but synthetic** | no noise/bias, smoother than the gait: the benefit of gating may differ on real data |
| SG-ODOM trajectory, velocity, GRF estimate, gate decision | **ESTIMATED** | never used as ground truth |
| Annotated contact labels, URDF/mesh, real IMU, a second trajectory, a variance over seeds | **UNAVAILABLE** | |

## 4. Configurations, setup problems and workarounds
Three comparable configurations (each with gate ON and OFF) plus the runs that document setup problems. All use the unmodified repository code; only parameters differ.

1. **The default configuration writes no trajectory** (run I): with the repo defaults (gate ON, force on/off 110/100 N, native startup) the node runs the full 129.7 s, executes 1455 contact updates and logs **0 trajectory rows**. Root cause (measured): the estimator starts logging only after a contact packet with all four feet. The simulated robot stands with 97-100 N on RF and LH (total ~492 N), below the 110 N 'on' threshold, and in a trot all four feet are never simultaneously gated in (0.0 % of samples with 110 N, 3.1 % with 95 N, 3.7 % for the robot flag). Not a bug: a threshold tuned for the real ANYmal D loads.
2. **The native startup bias estimate wrecks both arms** (runs A, B): with `bias_recalc_at_start: true` the 'stationary' test needs |gyro| < 0.01 rad/s but the standing simulated robot has ~0.03 rad/s, so the fallback averages 101 moving samples into a gyro bias of [0.003, -0.014, 0.022] rad/s. The dataset IMU has no bias, so this is pure error: ATE 17.88 m (OFF) and 17.28 m (ON), RPE 5 s rotation 6.37 deg. Workaround: `bias_recalc_at_start:=false`, manual bias 0.
3. **IMU extrinsic**: the repo config assumes the real ANYmal IMU mount; the dataset IMU is derived from the base pose (FRD at the base origin), so `params_anymal_tg.yaml` is the repo yaml with only `body_p_imu` changed to identity (stream converted to FLU).
4. Other setup issues solved (details in `runs/sg_odom/NOTES.md` section 4): ROS 1 bag read with pure-python `rosbags`; GTSAM develop built locally (the repo needs `ExtendedPose3.h`); pinocchio extracted into a local prefix; the node needs SIGINT to flush its CSVs.

**Configurations**: **P** = `bias_recalc_at_start:=false`, gate thresholds 95/85 N (the only gating parameter changed; chosen a priori from the 97 N standing load, not tuned on the result); **Q** = authors' thresholds 110/100 N with `disable_full_contact_initialization:=true` for both arms; **R** = Q with the IMU reconstructed from the 400 Hz state; **N** = native bias startup (runs A, B); **D** = repo defaults (run I). C2/D2 are repeats of C/D: identical to the digit (deterministic).

| run | cfg | gate | IMU | on/off N | native bias | full-contact init | ATE SE(3) (m) | final error (m) | RPE 1 s (m) | RPE 5 s (m) | RPE 5 s rot (deg) | path ratio | update rate (Hz) | node CPU (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E_state_zb_ds | P | OFF | dataset | - | no | yes | 1.81 | 3.08 | 0.067 | 0.281 | 0.18 | 0.961 | 14.7 | 15.0 |
| F_gate95_zb_ds | P | ON | dataset | 95/85 | no | yes | 0.22 | 0.32 | 0.039 | 0.093 | 0.16 | 1.002 | 11.3 | 16.0 |
| D_state_noinit_ds | Q | OFF | dataset | - | no | no | 1.95 | 3.15 | 0.171 | 0.496 | 0.56 | 0.984 | 14.7 | n/r |
| C_gate_noinit_ds | Q | ON | dataset | 110/100 | no | no | 0.42 | 0.39 | 0.145 | 0.333 | 0.53 | 1.023 | 11.3 | n/r |
| H_state_noinit_rec | R | OFF | reconstructed | - | no | no | 1.70 | 2.70 | 0.054 | 0.260 | 0.89 | 0.955 | 15.0 | 18.2 |
| G_gate_noinit_rec | R | ON | reconstructed | 110/100 | no | no | 0.38 | 1.03 | 0.018 | 0.059 | 0.99 | 0.998 | 11.6 | 19.5 |
| A_state_ds | N | OFF | dataset | - | yes | yes | 17.88 | 43.35 | 0.086 | 0.439 | 6.37 | 0.967 | 14.7 | n/r |
| B_gate95_ds | N | ON | dataset | 95/85 | yes | yes | 17.28 | 42.39 | 0.061 | 0.350 | 6.34 | 1.016 | 11.3 | n/r |
| C2_gate_noinit_ds_repeat | Q | ON | dataset | 110/100 | no | no | 0.42 | 0.39 | 0.145 | 0.333 | 0.53 | 1.023 | 11.3 | 15.3 |
| D2_state_noinit_ds_repeat | Q | OFF | dataset | - | no | no | 1.95 | 3.15 | 0.171 | 0.496 | 0.56 | 0.984 | 14.7 | 13.5 |
| I_gate_defaults_nativeinit | D | ON | dataset | 110/100 | yes | yes | no trajectory (0 rows) | - | - | - | - | - | - | 14.8 |

## 5. Results
**Gate ON vs OFF** (SE(3) alignment, one trajectory of 142.7 m):
- ATE: P 1.81 to 0.22 m (x0.12), Q 1.95 to 0.42 m (x0.22), R 1.70 to 0.38 m (x0.22). Final error P 3.08 to 0.32 m.
- RPE 1 s: P 0.067 to 0.039 m, Q 0.171 to 0.145, R 0.054 to 0.018. RPE 5 s: P 0.281 to 0.093 m, Q 0.496 to 0.333, R 0.260 to 0.059. Rotation RPE is not improved (P 0.18 vs 0.16 deg, R 0.89 vs 0.99 deg): expected, the node reads the simulator orientation in both arms.
- Mechanism visible in the data: the ungated arm under-estimates the speed (path ratio 0.961 P, 0.955 R; the gated arm 1.002 P, 0.998 R; Fig. 2c), the signature of pinning feet that are still moving (my inference; the intervention that would isolate it, an oracle that drops only the moving-foot measurements, was not run).
- **Contact reliability** (config P): 2.77 % of the contact samples of the ungated arm have a reference foot speed above 0.1 m/s, 0.68 % of the gated arm's (mean reference foot speed 0.033 vs 0.023 m/s, p95 0.067 vs 0.036 m/s). At the update-event level 54 % of the foot measurements used by the ungated arm are ones the gate would reject, and 21 % of the ungated arm's update-level foot measurements have a foot above 0.1 m/s, against 0.7 % for the gated arm. Largest contact residual after an update (node metric): 0.083 m ungated vs 0.012 m gated (mean 0.0027 vs 0.0021 m). The arms' own estimated foot speed in contact (v_est + kinematics): mean 0.097 vs 0.075 m/s against the reference 0.023 (Fig. 5c); both are above the reference, the gated one is closer.

| robot flag | gate (P) | share of all flag-contact samples (%) | ref. foot speed mean (m/s) | p95 (m/s) | samples > 0.1 m/s (%) | measured force mean (N) |
|---|---|---|---|---|---|---|
| closed | gate accepts | 41.4 | 0.020 | 0.038 | 0.8 | 212 |
| closed | gate rejects | 12.0 | 0.050 | 0.131 | 7.7 | 200 |
| slipping | gate accepts | 33.3 | 0.026 | 0.035 | 0.5 | 267 |
| slipping | gate rejects | 13.3 | 0.078 | 0.289 | 10.1 | 289 |

- **Gate behaviour** (config P, all 4 feet): 801 measured touchdowns, 773 accepted (96.5 %); acceptance delay median 72.5 ms, p90 87.5 ms, max 200 ms (the 20-sample dwell is 50 ms plus force settling); 28 touchdowns never pass, all with a flag stance of at most 110 ms. The gate rejects 25 % of the robot-flag contact samples (P), 29 % (Q). It never adds contact where the flag says open (5 samples of 51 763).
- **Update frequency**: 11.3 Hz gated (694 touchdown + 762 timeout) vs 14.7 Hz ungated (795 + 1103): 23 % fewer corrections; contact measurements used 2596 vs 4456.
- **Runtime**: node CPU per 129 s replay (about 10-15 % of one core, 400 Hz state + 100 Hz IMU, pinocchio GRF at every state message): P 15.0 OFF vs 16.0 ON, Q (repeat runs) 13.5 vs 15.3, R 18.2 vs 19.5 s: the gate costs about +1.0 to +1.8 s (7-13 %), each a single measurement without repeats of the same configuration, so it is not separated from run-to-run noise. `replay_wall_s` is replay-bound (about 133 s), not a speed measure.
- **Startup excursion shared by both arms** (case 3): see section 7.

## 6. Hypotheses, refutation criteria and verdicts
| # | Hypothesis | Refuted if | Result | Verdict |
|---|---|---|---|---|
| H1 | The gate lowers ATE by at least a factor of two in matched pairs | any of P, Q, R has ATE_ON > 0.5 x ATE_OFF | ratios 0.12, 0.22, 0.22 | supported on this trajectory (n = 1, deterministic: no spread; not a statistical statement) |
| H2 | The gain comes from rejecting contacts taken while the foot moves | the gated contact set does not have a clearly lower share of moving-foot samples | 0.68 % vs 2.77 % (> 0.1 m/s), update-level 21 % vs 0.7 % | supported at the measurement level; the causal link to the ATE is not isolated (no oracle arm) |
| H3 | The gate rejects few true contacts and adds little latency | touchdown acceptance < 90 % or median delay > 100 ms | 96.5 %, 72 ms median; but it rejects 25 % of flag-contact samples, and with 110 N it rejects every sample of the standing feet | not refuted for touchdowns; refuted for the authors' threshold on this robot at standstill (case 1) |
| H4 | The benefit does not depend on the threshold | ATE_ON/ATE_OFF > 0.5 for one threshold | P 0.12 (95/85 N), Q 0.22 (110/100 N) | supported for these two values only; Q needs the full-contact-init workaround and has a larger RPE 1 s (0.145 vs 0.171 m, a startup transient) |
| H5 | The gate does not increase runtime by more than 25 % | CPU ON > 1.25 x OFF | +7 % to +13 % | not refuted (single measurements) |
| H6 | The gate also helps when the initialisation is corrupted | ATE_ON >= 0.9 x ATE_OFF in the native-bias pair | 17.28 vs 17.88 m (3 % lower) | refuted: the gate cannot repair a corrupted startup |
| H7 | Gating needs no robot-specific calibration | the default configuration produces a trajectory | default configuration logs no trajectory (run I) | refuted on this simulated robot: thresholds are robot-specific |

## 7. Failure cases (failure_cases.mp4, Fig. 9, `failure_cases.csv`)
1. **Gate rejects a true stance (authors' 110 N)**: standing at t = 16.75-20.9 s, RF and LH carry 97-100 N, reference foot speed < 0.01 m/s, flag closed, gate never accepts them (1660-1689 samples = 4.2 s). With 95/85 N (config P) they are accepted. Separately, in P the gate delays a stationary closed stance by up to 200 ms at touchdown (dwell + force settling), and 28 short touchdowns are never accepted.
2. **Gate accepts a foot that is moving**: LF at t = 40.56 s, the gate holds the foot in contact for 80 ms while the reference foot speed reaches 1.46 m/s under roughly 250-420 N (robot flag: slipping); LF at t = 125.51 s a foot at up to 1.66 m/s is kept for a few samples at lift-off. The gate sees force level and steadiness (3-sample release), not foot motion. 0.68 % of gated contact samples still have a foot above 0.1 m/s.
3. **Both arms drift: the stationary start**: until the first contact update (gated 20.94 s, ungated 21.34 s) the filter dead-reckons the IMU while the robot stands and trots in place without touchdown events (my inference for the missing updates: updates are triggered by touchdowns); the estimated displacement error reaches 0.78 m at 21 s, identical in both arms; a constant start offset of about 0.64 m (gated) / 0.77 m (ungated) remains. The whole-run SE(3) alignment absorbs it, so ATE does not show it; RPE over 5 s does (worst window 0.65 m gated, 0.80 m ungated). A slow along-track drift remains in the ungated arm (Fig. 2c).
4. **Start-up configuration**: the all-feet condition and the native bias estimate (section 4, runs I, A, B).

## 8. Assumptions and limitations
- **One trajectory, deterministic runs** (C/D repeated bit-identically): no confidence interval; the ratios in H1 are not statistics.
- **Only the invariant EKF** was run; the fixed-lag smoother variant of SG-ODOM was not.
- Both arms read the simulator orientation; absolute accuracy is optimistic and the gain on a robot whose orientation comes from an onboard estimator may differ. The synthetic IMU has no noise, bias or impact vibration.
- Contact flags and wrenches are simulator outputs. Impact spikes of 1-1.8 kN at touchdown exist in the simulated wrench, a plausible stand-in for real transients (my inference). The simulator's `slipping` flag labels more than half of the stance of the front legs without physical sliding, so it cannot serve as a slip label.
- The reference foot velocity uses a finite difference of the FK foot position (400 Hz) and the provided twist: noise of a few cm/s in stance (median 0.023 m/s). The threshold 0.1 m/s for 'moving' is a convention, not a measured quantity.
- Threshold 95/85 N (P) is a robot-specific parameter changed from the authors' value, set a priori from the standing load; Q uses the authors' value.
- SE(3) alignment uses the whole run (including the future), so the 'error to date' curves in the videos are retrospective.
- Node CPU values are single measurements; Q's CPU comes from the repeat runs.
- The robot in the videos is a schematic from /tf_static link offsets and joint angles, not a mesh; its body extents are chosen.
- Fig. 8c: the FK foot positions agree with the provided foot positions to 12.3 mm mean (ANYmal D geometry), which supports, but does not prove, the schematic.
- `results.rrd` was **not produced**: the Rerun SDK is not installed and was not downloaded.

## 9. Deliverables and reproduction
`demo.mp4` (gate in action), `gt_comparison.mp4` (estimate vs GT, foot velocity), `ablation.mp4` (ON vs OFF, three configurations), `failure_cases.mp4`; `metrics.csv` (+ `metrics_definitions.csv`), `per_frame.csv`, `contact_stats.csv`, `touchdowns_gated.csv`, `touchdowns_rejected.csv`, `failure_cases.csv`; `figures/fig1..fig9` (pdf + png): trajectories, drift, contact timeline, gating signals, foot velocity reliability, metrics, gate behaviour, schematic check, failure cases.
```
cd tartanground/07_sg_odom
python3 -I sg_analysis.py            # metrics.csv, per_frame.csv, contact_stats.csv, failure_cases.csv (14 s)
python3 -I sg_report.py              # figures + metrics_definitions.csv + this file
python3 -I sg_videos.py demo --workers=8   # also gt_comparison, ablation, failure_cases (CPU, Open3D EGL, minutes each)
# the runs themselves: runs/sg_odom/run_one.sh <tag> <state|stability_gate> <dataset|reconstructed> 1   (parameters in runs/sg_odom/NOTES.md section 4)
```
Video layout: 1920x1080, H.264 yuv420p, 10 fps; replay speed 1.5x (demo, gt_comparison), 2x then result cards (ablation), 0.1x to 1x in the failure cases (stated on each segment).
