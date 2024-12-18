# 01 FoundationVIO on TartanGround: does inertial fusion recover metric scale?

Independent evaluation of [FoundationVIO](https://github.com/ori-drs/FoundationVIO) (arXiv 2610.14951; upstream commit
`a4148a6`, unmodified) on TartanGround P0000 (omnidirectional wheeled robot, 589 frames, ~111 m).

**Status:** run and evaluated (5 configurations, one run each). Full write-up: [`deliverables/evaluation.md`](deliverables/evaluation.md).

| run | ATE SE(3) (m) | Sim(3) scale | path ratio |
|---|---|---|---|
| full (IMU + loop closure) | 2.91 | 1.17 | 0.65 |
| no IMU (loop closure) | 4.80 | 2.00 | 0.38 |
| consumer-grade IMU noise (odometry) | 3.93 | 1.20 | 0.67 |

- H1 (scale within 5 %, ATE < 2 % of path) **refuted**. The inertial contribution is real (scale 2.00 -> 1.17 with IMU) but not metric.
- Adding consumer-grade IMU noise changed nothing measurable (3.930 m vs 3.930 m); the dataset IMU is synthetic (derived from ground truth).

![metric scale](deliverables/v2/figures/fig2_metric_scale.png)

Video: [`../../media/foundationvio_gt_comparison.mp4`](../../media/foundationvio_gt_comparison.mp4)

## Files
- `adapter_foundationvio.py`: exports TartanGround into the layout FoundationVIO's loader expects.
- `fvio_analysis.py`, `fvio_report.py`, `fvio_videos.py`, `fvio_v2_*.py`: metrics, figures, report and videos.
- `../runs/foundationvio/`: run wrapper, configs, per-run metrics and notes (`NOTES.md`).
- `deliverables/`: `evaluation.md`, `metrics.csv`, per-frame/per-batch CSVs, figures (`figures/`, `v2/figures/`).
- `tests/`: input-contract tests.
