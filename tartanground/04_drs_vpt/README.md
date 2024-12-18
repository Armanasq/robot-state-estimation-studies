# 04 DRS-VPT on TartanGround: zero-shot camera-to-LiDAR registration on rendered data

Independent evaluation of [DRS-VPT](https://github.com/ori-drs/drs-vpt) (Fu & Fallon, arXiv 2609.12557; upstream commit
`a13d571`, released weights, unmodified) on 295 image/scan pairs of TartanGround P0000, using the paper's protocol
(random rigid scan offset, no pose prior).

**Status:** run and evaluated. Full write-up: [`deliverables/evaluation.md`](deliverables/evaluation.md).

| metric | transformer only | full DRS-VPT |
|---|---|---|
| camera-centre error, median (m) | 0.639 | 0.179 |
| rotation error, median (deg) | 4.97 | 0.75 |
| recall (< 5 deg and < 2 m) | 48.1 % | 69.5 % |

- Recall 69.5 % here vs 99.7 % reported on KITTI and 100 % in my own KITTI re-run (`../../slam_eval/`).
- Failures concentrate in two regimes (open field: recall 48 %; close wall: recall 12 %).
- The model's mean per-point confidence predicts the error on this data (Spearman rho = -0.64 translation, -0.67 rotation).
- One trajectory, one environment; the cause of the domain gap is not isolated.

![quantitative](deliverables/v2/figures/fig2_quantitative.png)

Video: [`../../media/drs_vpt_demo.mp4`](../../media/drs_vpt_demo.mp4)

## Files
- `run_drs_vpt_tg.py` (inference), `drs_analysis.py`, `make_report.py`, `video*_drs_vpt.py`, `drs_v2_*.py` (analysis, figures, videos).
- `deliverables/`: `evaluation.md`, `metrics.csv`, figures. Raw per-frame results: `../runs/drs_vpt/metrics.json`.
