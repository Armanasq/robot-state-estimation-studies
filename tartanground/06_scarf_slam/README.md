# 06 ScaRF-SLAM on TartanGround: does scale-consistent dense mapping hold up against the official reference geometry?

Independent evaluation of [ScaRF-SLAM](https://github.com/ori-drs/ScaRF-SLAM) (upstream commit `1f7f203`, unmodified;
file mode with given poses; DA3-BASE depth model instead of the default giant model) on TartanGround P0000 (6 runs).

**Status:** run and evaluated. Full write-up: [`deliverables/evaluation.md`](deliverables/evaluation.md).

- F1@5 cm 0.427 (whole region) / 0.560 (viewed region) with ground-truth poses.
- H1 (the scale-consistency step improves F1) **refuted**: 0.560 with it vs 0.593 (frame scale only) and 0.575 (none).
- H2 (F1 falls with pose error) **supported**: 0.560 > 0.506 > 0.327 > 0.146 for GT, 0.1 m/1 deg, 0.3 m/3 deg noise, KISS-ICP poses.
- Single run per configuration (no seeds); smaller depth model than the paper's default.

![pose source](deliverables/v2/figures/v2_fig4_pose_source.png)

Video: [`../../media/scarf_slam_demo.mp4`](../../media/scarf_slam_demo.mp4)

## Files
- `adapter_scarf.py` (export), `scarf_analysis.py`, `scarf_report.py`, `scarf_videos.py`, `scarf_v2_*` (analysis, figures, videos).
- `../runs/scarf_slam/`: configs (main + ablations), run/eval scripts, per-run metrics, `NOTES.md`.
- `deliverables/`: `evaluation.md`, CSVs (per keyframe, per submap, per class, F-curves), figures.
