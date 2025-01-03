# 05 LAPS on TartanGround: does the replay pool reduce forgetting in incremental neural LiDAR mapping?

Independent evaluation of [LAPS](https://github.com/dongjae0107/LAPS) (upstream commit `eda0a37`, unmodified) on
TartanGround P0000 with ground-truth poses (9 runs including repeat seeds).

**Status:** run and evaluated. Full write-up: [`deliverables/evaluation.md`](deliverables/evaluation.md).

- **Uncertainty-driven sampling is dead code in the released configuration:** the uncertainty score is at most 100 by
  construction while the threshold is 980; over all 39 dumps the maximum score was 100.0, and switching sampling off
  gives byte-identical meshes. The dead branch still costs GPU memory (1.57 vs 1.24 GiB at the end of the run).
- F-score@10 cm 0.664 (repeat seeds 0.650-0.680). Reliability-based retention was not distinguishable from random
  retention (H1 not supported; paired persistence difference +1.08 points, 95 % CI [-1.65, +4.04]).
- Short sequence (589 scans) with few revisits: a longer trajectory could change the retention result.

![uncertainty dead code](deliverables/v2/figures/fig4_uncertainty_dead_code.png)

Video: [`../../media/laps_demo.mp4`](../../media/laps_demo.mp4)

## Files
- `adapter_laps.py` (export), `laps_analysis.py`, `laps_report.py`, `laps_videos.py`, `laps_v2_*` (analysis, figures, videos).
- `../runs/laps/`: configs, run scripts (probe that dumps the replay pool), per-run metrics, seeds, `NOTES.md`.
