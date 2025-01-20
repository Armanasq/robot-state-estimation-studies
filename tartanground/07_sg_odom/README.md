# 07 SG-ODOM on TartanGround ANYmal: does a stability gate on foot contacts improve legged proprioceptive odometry?

Independent evaluation of [SG-ODOM](https://github.com/ori-drs/SG-ODOM) (arXiv 2611.20710; upstream commit `b628c67`,
unmodified, built for ROS 2 Humble with GTSAM `9385942` and pinocchio 4.1.0) on TartanGround `Data_anymal/Downtown/P2000`
(simulated ANYmal, 129 s, 142.7 m). Gate ON vs OFF differ only in `anymal_contact_classifier`; 11 runs.

**Status:** run and evaluated. Full write-up: [`deliverables/evaluation.md`](deliverables/evaluation.md); run table: [`../runs/sg_odom/results.md`](../runs/sg_odom/results.md).

| configuration P | ATE SE(3) (m) | RPE 5 s (m) | final error (m) |
|---|---|---|---|
| gate OFF (robot contact flag) | 1.81 | 0.281 | 3.08 |
| gate ON (stability gate) | 0.22 | 0.093 | 0.32 |

- The gate accepts 773 of 801 touchdowns (96.5 %) with a median delay of 72.5 ms; moving-foot contact samples drop from 2.77 % to 0.68 %.
- Refuted where it fails: the gate cannot repair a corrupted initialisation (17.28 vs 17.88 m), and the default thresholds produced no trajectory on this robot (thresholds are robot-specific).
- Caveats: simulation, one trajectory, deterministic runs (no confidence intervals); both arms read the simulator orientation; setup workarounds are listed in `evaluation.md` §4.

![SG-ODOM](../../media/sg_odom.gif)

![quantitative](deliverables/v2/figures/fig_v2_2_quantitative.png)

Video: [`../../media/sg_odom_gt_comparison.mp4`](../../media/sg_odom_gt_comparison.mp4)

## Files
- `sg_analysis.py` (metrics + a Python re-implementation of the gate that reproduces the recorded C++ classifier output on 100 % of the 400 Hz samples of runs F, C and G), `sg_report.py`, `sg_videos.py`, `sg_v2_*`.
- `../runs/sg_odom/`: bag extraction, IMU preparation, replay publisher, parameters (`params_anymal_tg.yaml`), evaluation, `NOTES.md`.
