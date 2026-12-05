# Robot state-estimation studies

Independent evaluations of recent state-estimation, odometry and mapping methods for mobile and legged robots, plus a
ROS 2 legged-robot navigation simulation. Each study asks one falsifiable question, states how the ground truth was
obtained (provided / derived / estimated), reports ablations and failure cases, and lists its limitations. Studies
marked *pre-registered* fixed their hypotheses and analysis before the evaluation runs; post-hoc parts are labelled
*exploratory*. Upstream methods were run unmodified unless a patch is listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).

Companion repository: [**vio-health-monitor-ros2**](https://github.com/Armanasq/vio-health-monitor-ros2), a
pre-registered ROS 2 study of fault detection for OpenVINS on EuRoC.

<p>
<img src="media/sg_odom.gif" width="49%" alt="SG-ODOM gate ON vs OFF on the TartanGround ANYmal trajectory">
<img src="media/go2_sim.gif" width="49%" alt="Unitree Go2 navigating from A to B in Gazebo">
</p>

## Index

| study | question | data | headline result | status | folder |
|---|---|---|---|---|---|
| SG-ODOM stability gate | Does gating foot contacts by ground-reaction-force stability improve legged proprioceptive odometry? | TartanGround ANYmal (simulated), 142.7 m | ATE 0.22 m with the gate vs 1.81 m without; RPE 5 s 0.093 vs 0.281 m; 96.5 % of 801 touchdowns accepted (median delay 72.5 ms); the gate does not repair a corrupted initialisation | done; simulation, one trajectory, deterministic | [`tartanground/07_sg_odom`](tartanground/07_sg_odom/README.md) |
| FoundationVIO | Does inertial fusion give foundation-model monocular VIO metric scale? | TartanGround P0000 (synthetic IMU) | ATE 2.91 m, scale 1.17 with IMU vs 4.80 m, scale 2.00 without: real but not metric (H1 refuted) | done; one run per configuration | [`tartanground/01_foundationvio`](tartanground/01_foundationvio/README.md) |
| DRS-VPT on rendered data | Does zero-shot camera-to-LiDAR registration transfer to a new domain? | TartanGround P0000, 295 pairs | recall 69.5 % vs 99.7 % reported on KITTI; refinement cuts median error 0.64 -> 0.18 m; confidence predicts error (rho -0.64) | done; one environment | [`tartanground/04_drs_vpt`](tartanground/04_drs_vpt/README.md) |
| LAPS | Does the replay pool / uncertainty sampling reduce forgetting in neural LiDAR mapping? | TartanGround P0000, 9 runs | uncertainty sampling is unreachable code in the released config (score <= 100, threshold 980); retention not distinguishable from random; F@10 cm 0.664 | done; short sequence | [`tartanground/05_laps`](tartanground/05_laps/README.md) |
| ScaRF-SLAM | Does scale-consistent dense mapping improve the map against official reference geometry? | TartanGround P0000, 6 runs | F1@5 cm 0.560 (viewed); scale step not shown to help (H1 refuted); F1 falls monotonically with pose error (H2 supported) | done; smaller depth model, no seeds | [`tartanground/06_scarf_slam`](tartanground/06_scarf_slam/README.md) |
| TartanGround audit + baselines | What are the undocumented sensor conventions, and how do standard odometry baselines behave? | TartanGround P0000 | IMU is derived from ground truth; LiDAR has 16 rings (not 32); KISS-ICP tracks (ATE 4.19 m), ORB-SLAM3 stereo tracks 66.7 % of frames | done; 60 tests pass | [`tartanground/00_data_audit`](tartanground/00_data_audit/conventions.md), [`08_baselines`](tartanground/08_baselines/README.md) |
| KITTI odometry baselines | How do own stereo VO / point-to-plane ICP compare with ORB-SLAM3, KISS-ICP and LIO methods under one metric? | KITTI raw 0009 (333 m), 0052 | own scan-to-submap ICP: ATE 0.32 m, drift 1.46 %; KISS-ICP 0.41 m; ORB-SLAM3 1.02 m (drive 0009) | done; two drives | [`slam_eval`](slam_eval/README.md) |
| DRS-VPT self-assessment | Does an image-to-LiDAR localiser know when it is wrong? | KITTI raw, 2 drives | covariance miscalibrated both ways (NEES 0.1-0.3 on successes, 10-38 on failures); internal signals detect failures with AUROC 0.94-0.96 vs 0.61-0.70 for the covariance | done; pre-registered + exploratory | [`portfolio/01_drsvpt_uncertainty`](portfolio/01_drsvpt_uncertainty/REPORT.md) |
| Oxford Spires GT recovery | Can the withdrawn christ-church-01 ground truth be recovered? | Oxford Spires | one rigid transform (59.01 deg yaw + translation); 3.16 cm map residual vs 2.99 cm on a control sequence; split halves agree to 0.80 cm | done | [`portfolio/02_spires_cc01_gt`](portfolio/02_spires_cc01_gt/README.md) |
| IMU tilt as a drift flag | Does an IMU-only tilt estimate flag odometry drift on a car? | KITTI raw, 5 estimators | **negative** (0/9 evaluable cells): vehicle acceleration corrupts the reference (pitch RMSE 4.59 deg on 0009) | done; pre-registered | [`portfolio/03_imu_tilt_check`](portfolio/03_imu_tilt_check/REPORT.md) |
| Go2 navigation (ROS 2) | Can a Unitree Go2 (CHAMP gait) navigate A -> B with Nav2 + AMCL in Gazebo? | Gazebo Classic simulation | succeeded in 54.5 s sim time, 0 recoveries, 0.30 m final error; odometry from simulator ground truth (leg odometry unusable without foot contacts) | done; simulation | [`go2_sim`](go2_sim/README.md) |

## Reproducing a study

The repository is a collection of evaluations rather than a single estimator or a common leaderboard. Start with the study-specific report and its preregistration where present. Use [THIRD_PARTY.md](THIRD_PARTY.md) to identify upstream commits and patches, then follow the adapter's run notes and data preparation instructions. Record input hashes, model revisions, environment, seed, coordinate conventions and the exact command.

- [TartanGround test bed](tartanground/README.md): data layout, measured sensor conventions, per-method reports and test suite. Its IMU is derived from ground truth; this matters when interpreting learned inertial fusion.
- [KITTI odometry](slam_eval/README.md): evaluation adapters and trajectory alignment. Report coverage as well as error; failed or missing poses cannot be treated as zero error.
- [Short studies](portfolio/README.md): saved per-item results, figures and experiment-specific commands. The preregistered and exploratory findings have distinct evidential status.
- [Historical Go2 simulation](go2_sim/README.md): the original navigation demonstration uses simulator-derived odometry. The later [go2-nav-sim project](https://github.com/Armanasq/go2-nav-sim) evaluates a sensor-based odometry pipeline with ground truth used for AMCL initialization and scoring. Do not combine the two demonstrations as repetitions of one configuration.

The TartanGround suite is executed from its own directory with `python3 -m pytest`. Its markers distinguish contract, geometry, IMU, baseline and GPU tests; several require external data, model dependencies or recorded runs. A documentation-only review is not a successful rerun. Use the original per-study environments instead of installing all upstream research stacks into one environment.

## Figures
| | | |
|---|---|---|
| <img src="tartanground/07_sg_odom/deliverables/v2/figures/fig_v2_2_quantitative.png" width="260"><br>SG-ODOM gate ON vs OFF | <img src="tartanground/01_foundationvio/deliverables/v2/figures/fig2_metric_scale.png" width="260"><br>FoundationVIO metric scale | <img src="tartanground/04_drs_vpt/deliverables/v2/figures/fig2_quantitative.png" width="260"><br>DRS-VPT on TartanGround |
| <img src="tartanground/05_laps/deliverables/v2/figures/fig4_uncertainty_dead_code.png" width="260"><br>LAPS uncertainty threshold | <img src="tartanground/06_scarf_slam/deliverables/v2/figures/v2_fig4_pose_source.png" width="260"><br>ScaRF-SLAM vs pose source | <img src="slam_eval/figures/comparison_drive_0009.png" width="260"><br>KITTI 0009 odometry |
| <img src="portfolio/01_drsvpt_uncertainty/figs/fig2_cloudconf_vs_error.png" width="260"><br>DRS-VPT confidence vs error | <img src="portfolio/02_spires_cc01_gt/figs/residual_cdf.png" width="260"><br>Spires GT residuals | <img src="portfolio/03_imu_tilt_check/figs/imu_tilt_vs_oxts.png" width="260"><br>IMU tilt vs OXTS |

## Videos
**Watch in the browser:** [armanasq.github.io/robot-state-estimation-studies](https://armanasq.github.io/robot-state-estimation-studies/) (8 selected cinematic renders and demos, 1080p).

Short H.264 re-encodes of the full-length renders (click to play or download):

| video | size |
|---|---|
| [SG-ODOM: estimate vs ground truth, gate ON/OFF](media/sg_odom_gt_comparison.mp4) | 4.6 MB |
| [FoundationVIO: estimate vs ground truth](media/foundationvio_gt_comparison.mp4) | 3.5 MB |
| [DRS-VPT: registration without a pose prior](media/drs_vpt_demo.mp4) | 2.2 MB |
| [LAPS: incremental neural SDF and replay pool](media/laps_demo.mp4) | 1.2 MB |
| [ScaRF-SLAM: dense mapping with learned depth](media/scarf_slam_demo.mp4) | 2.3 MB |
| [KITTI 0009: ORB-SLAM3, KISS-ICP and own VO/ICP](media/kitti_0009_orbslam3_kissicp.mp4) | 3.0 MB |
| [Go2: A -> B with Nav2 in Gazebo](media/go2_A_to_B.mp4) | 1.8 MB |

## Layout
```
tartanground/    TartanGround test bed: common/ loaders + metrics, one folder per method, runs/ configs and notes, tests
slam_eval/       KITTI raw odometry harness (own VO + ICP, reference methods, DRS-VPT re-run)
portfolio/       three short studies on public code and data (two pre-registered)
go2_sim/         ROS 2 Humble package: Unitree Go2 + CHAMP + Nav2 in Gazebo
media/           short demo videos and GIFs
third_party_patches/   local patches to upstream code (see THIRD_PARTY.md)
```
Datasets, third-party source, environments, raw point clouds/meshes and full-resolution videos are not included.

## Licence
Own code: MIT (see [`LICENSE`](LICENSE)); upstream projects keep their own licences ([`THIRD_PARTY.md`](THIRD_PARTY.md)).

## Author and maintainer

**Arman Asgharpoor Golroudbari**

[ORCID](https://orcid.org/0000-0001-6271-4533) · [Google Scholar](https://scholar.google.com/citations?user=IlAgF9UAAAAJ) · [Academic website](https://armanasq.github.io/) · [GitHub](https://github.com/Armanasq) · [Academic email](mailto:A.Asgharpoor@ut.ac.ir)

## Citation

Cite the independent evaluation at the revision used, and cite the individual upstream estimators and datasets documented in [THIRD_PARTY.md](THIRD_PARTY.md). Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

```bibtex
@misc{asgharpoor2026robotsestudies,
  author = {Asgharpoor Golroudbari, Arman},
  title = {{Robot state-estimation studies: independent evaluations of odometry, VIO and mapping methods}},
  year = {2026},
  url = {https://github.com/Armanasq/robot-state-estimation-studies},
  note = {Research repository; specify the revision used}
}
```
