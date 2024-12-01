# Does an IMU-only tilt estimate flag odometry drift? (KITTI raw, pre-registered; result: NEGATIVE)

Date 2026-11-27. Protocol: `PREREGISTRATION.md` (saved 15:12, before any result was computed). Code: `tilt_check.py`,
`run_kiss_stress.py`. Raw numbers: `results/results.json` (pre-registered run), `results/run.log` (full table),
`results/results_posthoc_gyro_only.json` + `results/run_posthoc_gyro_only.log` (post-hoc, see below).

## Question
Does |roll/pitch from an IMU-only filter − roll/pitch implied by an estimator's trajectory| rise in the 1-s windows in
which that estimator is drifting?

## Data and what was run
- KITTI raw 2011_09_26 drives 0052 (78 frames, 8.3 m, ~1 m/s) and 0009 (447 frames, 333 m). These are the only KITTI
  raw drives on disk; nothing was downloaded. OXTS RT3003 at the synced ~10 Hz (median dt 0.100 s, max 0.110 s).
- Estimators (existing runs in `slam_eval/out`, `slam_eval/out2`, read-only; SHA256 prefixes in `results.json`):
  ORB-SLAM3 stereo (run r1), KISS-ICP (deskew + KITTI correction), ICP point-to-plane scan2scan, ICP scan2submap,
  stereo VO (LK+PnP). Camera poses moved to velodyne with T_velo_cam0 (as `compare.py`), then to the OXTS/IMU frame
  with T_velo_imu. All five passed the frame self-check, none dropped.
- Self-checks (asserted, passed): the filter converges to a static ±5° roll/pitch; my OXTS→pose code reproduces
  `gt_vel.npy` (< 1e-6 m); GT poses through the estimator pipeline reproduce OXTS roll/pitch (< 1e-6 rad).
- IMU-only tilt: SO(3) complementary filter (Mahony, Ki = 0, Kp = 0.5 rad/s, fixed, not tuned) on OXTS ax/ay/az and
  wx/wy/wz. The one use of GT is OXTS roll/pitch at frame 0, which initialises both the filter and every estimator.
- Label: window RPE_t over 10 frames (1 s) in the IMU frame. Drift event = RPE_t > max(τ·distance, 0.05 m),
  τ = 2 % primary, 5 % and 10 % secondary. Signal S_abs = combined |Δroll, Δpitch| at the window end. Secondary:
  S_delta (change of the disagreement over the window). Diagnostic: the same disagreement with OXTS tilt in place of the
  IMU filter ("oracle"). Statistics: AUROC, Spearman ρ, moving-block bootstrap (block 20, 2000×) 95 % CI, and a
  circular-shift null (all shifts 20…N−20).
- Stress (pre-registered, optional): KISS-ICP on 0009 with 10 % and 3 % of points kept (seed 0).

## Results

IMU-only tilt accuracy against OXTS (RMSE, deg, roll / pitch):

| drive | complementary filter (used) | gyro-only | accel-only |
|---|---|---|---|
| 0052 | 0.016 / 1.782 | 0.050 / 0.018 | 0.113 / 2.649 |
| 0009 | 1.452 / 4.594 | 0.140 / 0.225 | 2.772 / 5.288 |

The filter's pitch error reaches about ±10° on 0009 (`figs/imu_tilt_vs_oxts.png`) during acceleration and braking, which
the accelerometer reads as tilt. For comparison, the estimators' own tilt error against OXTS has a median of only
0.14–0.72° (stereo VO on 0009: 1.59°). The reference is 3–30× noisier than the quantity it is supposed to check.

Primary test, S_abs, τ = 2 % (CI = 95 % block bootstrap; p = circular-shift null):

| drive | estimator | windows | base rate | AUROC [CI] | Spearman ρ [CI] | shift null median / p |
|---|---|---|---|---|---|---|
| 0052 | ORB-SLAM3 | 68 | 0.50 | 0.564 [0.499, 0.758] | +0.020 [−0.093, +0.472] | 0.500 / 0.241 |
| 0052 | Stereo VO | 68 | 0.72 | 0.460 [0.241, 0.708] | +0.017 [−0.484, +0.518] | 0.604 / 0.621 |
| 0052 | KISS-ICP | 68 | 0.84 | 0.322 [0.211, 0.656] | −0.315 [−0.447, +0.260] | 0.628 / 1.000 |
| 0052 | ICP scan2scan | 68 | 0.96 | 0.128 (not evaluable: 3 negatives) | −0.244 | – |
| 0052 | ICP scan2submap | 68 | 0.79 | 0.214 [0.043, 0.925] | −0.338 [−0.609, +0.273] | 0.675 / 1.000 |
| 0009 | ORB-SLAM3 | 437 | 0.49 | 0.637 [0.463, 0.794] | −0.236 [−0.536, +0.112] | 0.444 / 0.241 |
| 0009 | Stereo VO | 437 | 0.72 | 0.656 [0.519, 0.783] | −0.425 [−0.642, −0.191] | 0.489 / 0.090 |
| 0009 | KISS-ICP | 429 | 0.44 | 0.592 [0.404, 0.799] | −0.216 [−0.518, +0.219] | 0.459 / 0.292 |
| 0009 | ICP scan2scan | 429 | 0.51 | 0.581 [0.409, 0.727] | −0.365 [−0.634, −0.085] | 0.509 / 0.185 |
| 0009 | ICP scan2submap | 429 | 0.42 | 0.584 [0.368, 0.788] | −0.212 [−0.541, +0.155] | 0.481 / 0.269 |
| 0009 | KISS-ICP keep 10 % (stress) | 429 | 0.46 | 0.594 [0.416, 0.793] | −0.223 [−0.512, +0.200] | 0.443 / 0.308 |
| 0009 | KISS-ICP keep 3 % (stress) | 429 | 0.46 | 0.605 [0.426, 0.796] | −0.199 [−0.477, +0.209] | 0.439 / 0.300 |

**Pre-registered criterion: NEGATIVE.** 9 of 10 nominal cells were evaluable, and none had AUROC CI lower bound > 0.6
with shift-null p < 0.05 (2 such cells were required). Where Spearman ρ against RPE_t is distinguishable from zero
(0009 stereo VO, 0009 scan2scan), it is **negative**.

Secondary results (all in `results/run.log`, none counted):
- τ = 5 % / 10 %: S_abs AUROCs on 0009 are 0.51–0.71 and no shift-null p is below 0.05. On 0052, KISS-ICP τ5 has
  0.637 [0.356, 0.889] with p = 0.000. S_delta has shift p < 0.05 in 5 cell × threshold entries: 0009 ORB-SLAM3 τ5
  0.766 [0.571, 0.912]; 0009 scan2submap τ5 0.771 [0.596, 0.953]; 0009 stereo VO τ2 0.687 [0.530, 0.808] and τ5 0.696
  [0.453, 0.882]; 0052 stereo VO τ10 0.603 [0.093, 0.846]. None of them has a CI lower bound > 0.6, and these are
  some of the many secondary comparisons.
- Oracle (OXTS tilt in place of the IMU filter, uses GT, not a detector): strong in several cells. Examples: 0009
  scan2scan τ5 AUROC 0.934 [0.879, 0.986]; 0009 scan2submap τ10 0.991 [0.977, 1.000]; 0052 stereo VO τ5
  0.992 [0.915, 1.000]; shift p = 0.000 in each. It is at or below 0.5 in other cells, for example 0009 ORB-SLAM3 at 0.37–0.41. So the
  estimators' tilt error carries drift information for some estimators. The IMU-only reference on a car is too poor
  to read it.
- Stress: dropping LiDAR points did not create more failures. Median window RPE_t was 0.128 / 0.127 / 0.130 m for
  100 / 10 / 3 % of points, while KISS-ICP's tilt error grew (median 0.28 → 0.44 → 0.72°). The stress therefore did
  not give the test more events to detect.
- POST-HOC (not pre-registered, decided after seeing the filter's pitch error): gyro-only integration as the
  reference. The criterion is still NEGATIVE (0/9 at τ = 2 %; highest 0009 stereo VO 0.656 [0.520, 0.803], p = 0.045). At τ = 5 % the nominal
  0009 AUROCs are 0.63–0.75, for example ORB-SLAM3 0.751 [0.597, 0.875], p = 0.000. Only the 10 %-points stress cell clears
  both bars (0.736 [0.603, 0.872], p = 0.005). Caution: OXTS gyro outputs come from a GNSS-aided INS that estimates the gyro biases, so "gyro-only" here
  is not IMU-only in a deployable sense. Its 0.02–0.23° RMSE is optimistic for a consumer IMU.

## Interpretation (my inference)
`figs/signal_vs_rpe_0009.png` shows the same three ~8–10° humps in S_abs for every estimator. The signal tracks the
car's longitudinal acceleration, which corrupts the filter's pitch, and does not track estimator drift. The
negative ρ and the mildly above-0.5 AUROCs at τ = 5 % are consistent with a speed/dynamics confound. Relative-error
labels fire more when the car is slow, and the filter errs most when it accelerates or brakes. Neither is
evidence that the estimator is failing.

## Limits
- A car, not a legged or aerial robot. Tilt changes are small (OXTS roll/pitch stay within ±5°), so a tilt check has little
  to see, while longitudinal acceleration is large.
- Only 10 Hz synced OXTS samples. The rates are point samples, not integrated increments, so gyro integration has
  aliasing error. A raw 100 Hz IMU and an accelerometer gate or speed-aided centripetal compensation (not IMU-only)
  would change the filter's accuracy.
- The ground truth is the same OXTS INS that supplies the "IMU" data, so the two are not independent. OXTS relative
  accuracy over 1 s is unknown; the 5 cm floor only partly covers it.
- Two drives, and 0052 is 7.8 s at walking speed. Windows overlap (stride 1). The block bootstrap and circular-shift
  null are approximate, and the shift null does not control for slow shared trends.
- Estimator runs are single runs (ORB-SLAM3 r1). There was no real failure (track loss) in any run, so "drift event" means
  above-threshold local error, not failure.

## Related work and what is not new
- Sukkarieh, Nebot, Durrant-Whyte, "A high integrity IMU/GPS navigation loop for autonomous land vehicle
  applications", IEEE T-RA 15(3), 1999, doi:10.1109/70.768189 (https://dblp.uni-trier.de/rec/journals/trob/SukkariehND99.html).
  Checks inertial predictions against an aiding sensor for fault detection, the classic form of this idea. **S**
- Babu, Cyganski, Duckworth, Kim, "Detection and resolution of motion conflict in visual inertial odometry", ICRA
  2018, doi:10.1109/ICRA.2018.8460870 (https://researchr.org/publication/BabuCDK18). Flags IMU-vs-vision
  disagreement inside VIO. **S**
- Zhang, Kaess, Singh, "On degeneracy of optimization-based state estimation problems", ICRA 2016
  (https://frc.ri.cmu.edu/~zhangji/publications/ICRA_2016.pdf). Detects degenerate directions from the problem's own
  constraints. **S**
- Nobili, Tinchev, Fallon, "Predicting alignment risk to prevent localization failure", ICRA 2018
  (https://ori.ox.ac.uk/media/5610/2018icra_nobili.pdf). Predicts ICP failure from overlap and constraint geometry. **S**
- Tuna, Nubert, Nava, Khattak, Hutter, "X-ICP: Localizability-aware LiDAR registration for robust localization in
  extreme environments", IEEE T-RO 40, 2024 (https://arxiv.org/abs/2211.16335). Per-direction localizability from
  correspondences. **S**
- Chi-square innovation / NIS / NEES consistency tests (Bar-Shalom et al., *Estimation with Applications to Tracking
  and Navigation*, 2001) are the standard filter self-check. **U**

What is not new: comparing an independent inertial attitude with a fused estimate to detect faults (integrity
monitoring has done this since the 1990s). Degeneracy- and localizability-based self-assessment is also more direct
and better established. This study adds only a small, pre-registered negative datapoint: on a car with 10 Hz OXTS, an
accelerometer-corrected tilt reference is too inaccurate to flag 1-s odometry drift, even though the estimator tilt
error itself is informative (oracle).
(Tags: **S** = verified from search-result metadata only, abstract not read in full; **U** = from memory.)
