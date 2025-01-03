# ScaRF-SLAM on TartanGround P0000: evaluation

## 1. Objective
ScaRF-SLAM (github.com/ori-drs/ScaRF-SLAM) decouples robust camera tracking from learned dense mapping (Depth-Anything-3, DA3) and enforces geometric (scale) consistency between reconstruction submaps. This experiment asks, on one TartanGround trajectory and against the dataset's **official** reference geometry, (i) how accurate the dense map and the DA3 depth are, (ii) whether the two scale-consistency steps (frame scale, submap scale) improve the map, and (iii) how much of the map error is mapping error and how much is inherited from the pose source.

## 2. Protocol
- **Data**: P0000 (omnidirectional wheeled robot, environment HQWesternSaloon: an outdoor western street with sand, wooden buildings and porches), 589 frames at 10 Hz; every 4th frame is a keyframe (146 keyframes, sec_skip 0.32 s), 29 submaps of 6 views (stride 5). Pinhole 640x640, fx = fy = 320; DA3 runs at 504x504.
- **Mode**: file mode, `use_slam: false`. ScaRF consumes **given** camera poses and RGB; poses are never changed (output = input to 1e-6 m). **There is no loop closure and no pose-graph optimisation in this mode.** What the pipeline does instead: it builds a covisibility graph (SuperPoint + LightGlue matches between keyframes seen from nearby poses, <= 3 m, <= 30 deg), uses it to link submaps, and solves one scale per submap in a final global pass (`submap_scale_opt`); a per-frame scale inside each 6-view batch (`frame_scale_opt`) is applied earlier. Figure 5 and the `demo.mp4` link sequence show this graph (31 submap links from 71 matched frame pairs, real match counts, from the first run `out/` whose configuration is identical to `gt_main`; its submap scales equal those of `gt_main`, max |diff| = 0).
- **Model**: DA3-BASE (541 MB), not the repository default DA3NESTED-GIANT-LARGE (6.76 GB; it did not download on the shared link). BASE has no sky output, so ScaRF falls back to its p99-depth sky filter. Quality may be below the published setting.
- **Runs** (single run per row, no seeds): `gt_main` (GT poses, frame + submap scale), `gt_no_submap_scale` (frame scale only), `gt_no_scale_opt` (neither), `pert_0.1m_1deg` and `pert_0.3m_3deg` (GT + i.i.d. per-frame noise, seed 0, measured RMS 0.0998 m / 1.005 deg and 0.296 m / 3.01 deg), `kiss` (KISS-ICP poses converted to the camera frame, 141 keyframes). The scale switches are the repository's own config booleans; the repository is unmodified.
- **Reconstruction metrics** (all recomputed here from the dumped clouds by `scarf_analysis.py`; they agree with the experiment's own `metrics_all.csv` to <= 4.7e-05): the pose-source world is aligned to GT by Sim(3) fitted on camera centres + axis points (identity for GT poses); recon points are restricted to <= 12 m of the trajectory; accuracy = recon -> nearest reference point, completeness = reference -> nearest recon point; precision / recall = fraction below 3 / 5 / 10 cm; F1 = 2PR/(P+R); **Chamfer-L1 = 0.5 (mean accuracy + mean completeness)** in metres. Two completeness variants: **whole** (all 2,489,582 reference points of the observable region) and **viewed** (1,431,019 points, 57%: those visible in at least one mapped keyframe, projected with the GT pose, |GT depth - z| < 0.15 m, z <= 12 m). F1 "viewed" is the fidelity-of-what-was-seen score; "whole" also charges the method for geometry no keyframe observed (behind the camera, > 12 m, occluded faces). Primary comparison metric below: **F1@5 cm, viewed**. Mean values are heavy-tailed; medians are given alongside.
- **Depth metrics** (146 keyframes per run): DA3 depth (after DA3's own pose-scale alignment, times ScaRF's frame scale) vs the PROVIDED planar depth resized (nearest) to 504; mask = GT in (0.3, 100) m, sky / far field > 100 m excluded (26% of pixels on average); AbsRel, RMSE, delta < 1.25. Also raw (no frame scale) and per-frame median-aligned variants.
- **Submap diagnostics**: `submaps.npz` holds every 8th fused point before the submap step (scale 1) and after; scaling is about the anchor camera centre (verified to 1.2e-5 m). An **oracle scale** per submap (the scale about the anchor that minimises the median distance to the reference; 4000 points, bounded scalar search 0.8-1.3) is a diagnostic that uses the reference and is never an input.
- **GT-depth oracle row**: the PROVIDED depth back-projected with GT poses (every 3rd pixel, <= 12 m), scored with the same code: it is what a perfect-depth cloud scores on this metric, i.e. the floor set by the reference and by the depth/reference mismatch, not a method.

## 3. Ground-truth provenance
| Quantity | Status | Note |
|---|---|---|
| Camera poses (GT) | **PROVIDED** | `pose_lcam_front.txt`, body NED, converted with the measured camera rotation (`00_data_audit`) |
| Metric depth | **PROVIDED** | `depth_lcam_front` planar depth, float32 in PNG; sky / far field > 100 m masked |
| Reference geometry | **PROVIDED** | official global RGB point cloud of HQWesternSaloon (byte-exact archive match); same world as the poses |
| Observable region (<= 12 m of the trajectory, 2,489,582 points) | **DERIVED** | subset of the provided cloud |
| Viewed-region mask | **DERIVED** | visibility of reference points in the mapped keyframes (provided depth + poses) |
| Semantic class of reference / recon points | **DERIVED** | reference points take the class of the nearest provided semantic point (< 5 cm); recon points take the class of their nearest reference point |
| KISS-ICP poses | **ESTIMATED** | LiDAR odometry, ATE Sim(3) 2.12 m, path x1.11, Sim(3) scale 1.13 |
| Perturbed poses | **ESTIMATED (synthetic)** | GT + i.i.d. Gaussian noise, seed 0 |
| DA3 depth, ScaRF clouds, scales | **ESTIMATED** | never used as ground truth |
| Oracle submap / frame scales | **DERIVED diagnostics** | computed against the reference or the provided depth; not inputs |
| Loop closure, pose-graph correction | **UNAVAILABLE** | not used in file mode (`use_slam: false`); poses are fixed |
| Ground-truth scale per submap | **UNAVAILABLE** | no such quantity exists; only the oracle above |
| `results.rrd` | **not produced** | Rerun is not installed here and was not downloaded |
| Official `scripts/eval_utils/compare_pts.py` | **not run** | own implementation with the same definitions (cross-check against that script not done) |

## 4. Results
### 4.1 Reconstruction vs the official reference (observable region; P = precision, R = recall, thresholds 3 / 5 / 10 cm)
| run | pose ATE Sim(3) (m) | P | R viewed | F1 viewed | F1 whole | accuracy median / mean (cm) | Chamfer-L1 whole / viewed (m) |
|---|---|---|---|---|---|---|---|
| gt_main | 0.000 | 0.326 / 0.527 / 0.798 | 0.436 / 0.599 / 0.743 | 0.373 / 0.560 / 0.769 | 0.288 / 0.427 / 0.582 | 4.7 / 13.1 | 0.449 / 0.188 |
| gt_no_submap_scale | 0.000 | 0.385 / 0.574 / 0.822 | 0.488 / 0.613 / 0.740 | 0.431 / 0.593 / 0.779 | 0.331 / 0.450 / 0.592 | 4.1 / 12.5 | 0.443 / 0.185 |
| gt_no_scale_opt | 0.000 | 0.355 / 0.546 / 0.805 | 0.487 / 0.608 / 0.724 | 0.410 / 0.575 / 0.762 | 0.322 / 0.444 / 0.586 | 4.4 / 12.8 | 0.436 / 0.185 |
| pert_0.1m_1deg | 0.096 | 0.260 / 0.430 / 0.713 | 0.479 / 0.614 / 0.747 | 0.337 / 0.506 / 0.729 | 0.274 / 0.402 / 0.567 | 6.0 / 13.9 | 0.445 / 0.186 |
| pert_0.3m_3deg | 0.293 | 0.137 / 0.237 / 0.444 | 0.351 / 0.526 / 0.717 | 0.197 / 0.327 / 0.548 | 0.173 / 0.283 / 0.465 | 11.8 / 20.0 | 0.416 / 0.208 |
| kiss | 2.121 | 0.058 / 0.108 / 0.211 | 0.144 / 0.227 / 0.385 | 0.083 / 0.146 / 0.273 | 0.073 / 0.127 / 0.235 | 30.4 / 45.5 | 0.602 / 0.428 |
| oracle_gt_depth (not a method) | 0 | 0.978 / 0.994 / 0.999 | 0.800 / 0.895 / 0.966 | 0.880 / 0.942 / 0.983 | 0.631 / 0.690 / 0.745 | 1.1 / 1.2 | 0.223 / 0.017 |

Figures: `fig6_reconstruction_error_heatmap` (error heat map, colour scale **0-0.20 m, turbo, clipped**), `fig7_final_vs_reference` (reconstruction vs reference, viewed region, P/R curves, oracle).

### 4.2 Depth (PROVIDED depth, sky masked; mean over 146 keyframes)
| run | AbsRel raw DA3 | AbsRel x frame scale | AbsRel median-aligned | AbsRel GT <= 12 m | RMSE (m) | delta < 1.25 | std of submap scales |
|---|---|---|---|---|---|---|---|
| gt_main | 0.094 | 0.092 | 0.078 | 0.061 | 9.57 | 0.902 | 0.040 |
| gt_no_submap_scale | 0.094 | 0.092 | 0.078 | 0.061 | 9.57 | 0.902 | 0.000 |
| gt_no_scale_opt | 0.094 | 0.094 | 0.078 | 0.064 | 9.50 | 0.904 | 0.000 |
| pert_0.1m_1deg | 0.104 | 0.105 | 0.079 | 0.076 | 9.53 | 0.900 | 0.065 |
| pert_0.3m_3deg | 0.139 | 0.142 | 0.085 | 0.117 | 9.38 | 0.847 | 0.111 |
| kiss | 0.308 | 0.313 | 0.090 | 0.294 | 9.80 | 0.412 | 0.188 |

AbsRel by GT range (gt_main): 0-2 m: 0.067 | 2-4 m: 0.046 | 4-6 m: 0.072 | 6-8 m: 0.102 | 8-12 m: 0.160 | 12-20 m: 0.170 | 20-40 m: 0.324 | 40-100 m: 0.668. Worst keyframes: frame 100 (AbsRel 0.458), frame 80 (AbsRel 0.339), frame 68 (AbsRel 0.224). The frame scale moves the scale towards the per-frame oracle (median GT/pred) in 52% of keyframes (Spearman between applied and oracle frame scale 0.27). Figures 1-2.

### 4.3 Submap scale correction (gt_main)
Scales found: 0.919 .. 1.128 (std 0.040); oracle scales 0.92 .. 1.10. Median distance to the reference over all submap points: 6.70 cm before, 7.12 cm after (mean 102.55 -> 103.55 cm). Per submap the step lowers the median error in 15/29 submaps (median change -0.10 cm); Spearman(applied, oracle) = 0.54 (p = 0.003, n = 29). The submap dumps are unfiltered (the global cloud is filtered by ScaRF), hence the heavier tail (mean 103 cm) than the global-cloud mean accuracy of 13.1 cm. Figures 3-5.

### 4.4 Runtime and GPU memory (shared GPU, flock: wall times are NOT a benchmark)
| run | wall (s) | DA3 (s) | feature match (s) | frame scale (s) | submap scale (s) | fusion (s) | GPU alloc / reserved (MiB) |
|---|---|---|---|---|---|---|---|
| gt_main | 159 | 13.9 | 22.6 | 3.5 | 9.2 | 7.7 | 2501 / 3084 |
| gt_no_submap_scale | 152 | 13.5 | 22.6 | 3.3 | 0.0 | 7.5 | 2501 / 3084 |
| gt_no_scale_opt | 154 | 15.1 | 0.0 | 0.0 | 0.0 | 9.6 | 2495 / 3172 |
| pert_0.1m_1deg | 268 | 34.6 | 32.7 | 2.3 | 17.4 | 9.8 | 2501 / 3084 |
| pert_0.3m_3deg | 164 | 15.2 | 24.6 | 0.3 | 12.6 | 7.9 | 2501 / 3084 |
| kiss | 204 | 17.7 | 28.1 | 1.2 | 17.5 | 8.1 | 2501 / 3084 |

## 5. Hypotheses, refutation criteria and verdicts
| # | Hypothesis | Refuted if | Result | Verdict |
|---|---|---|---|---|
| H1 | The scale optimisation improves F1 (GT poses) | F1@5 cm viewed of `gt_main` does not exceed **both** ablations by >= 0.01 (a priori margin; no seed variance was measured) | `gt_main` 0.560 vs frame-only 0.593 (-0.033) and none 0.575 (-0.015); F1@3 0.373 / 0.431 / 0.410; whole-region F1@5 0.427 / 0.450 / 0.444 | **REFUTED** |
| H2 | F1 falls monotonically with pose error (GT, 0.1 m/1 deg, 0.3 m/3 deg, KISS-ICP ordered by ATE) | any increase along that order in F1@5 cm viewed | F1@5 viewed 0.560 > 0.506 > 0.327 > 0.146; f1 3cm viewed monotone, f1 5cm viewed monotone, f1 10cm viewed monotone, f1 3cm monotone, f1 5cm monotone, f1 10cm monotone; Spearman(ATE, F1@5) = -1.00 (n = 4) | **SUPPORTED** |
| H3 | The pose source adds more error than the mapper's own floor ("tracking error dominates mapping error") | increment of the median accuracy over the GT-pose run (the mapping floor, 4.7 cm) is smaller than the floor | 0.1 m/1 deg: +1.3 cm; 0.3 m/3 deg: +7.1 cm; KISS-ICP: +25.7 cm. F1@5 viewed lost: 0.055 / 0.234 / 0.414 of a mapping-only shortfall of 0.440 | **SUPPORTED for 0.3 m/3 deg and KISS-ICP; refuted for 0.1 m/1 deg** (crossover between ATE 0.1 and 0.3 m) |
| H4 (added) | The submap scales ScaRF finds track the oracle scales | Spearman(applied, oracle) < 0.5 | Spearman 0.54 (p = 0.003); step improves 15/29 submaps | **SUPPORTED** |

Figures 8-9 (ablations), 10 (failure cases).

## 6. Reading, surprises
- **The scale steps do not help on GT poses.** Removing the submap step raises F1@5 (viewed) from 0.560 to 0.593; removing both gives 0.575. Differences of 0.02-0.03 are about what one run per row cannot separate from run-to-run effects (not measured), so the defensible statement is "no benefit shown", with a point estimate that leans against the step. The per-submap picture is mixed: the applied scales are positively rank-correlated with the oracle scales (Spearman 0.54, so the sign of the correction carries information), but applying them lowers the median error in 15/29 submaps (about half) and on average raises it (7.73 cm at scale 1, 8.22 cm applied, 6.44 cm at the oracle scale, same 4000-point subsample): the headroom exists (-17%) but the step does not capture it, and one submap (10, scale 1.128 against an oracle of 1.03) is made +8.8 cm worse. Possible reason (my inference, untested): DA3 receives the GT extrinsics and aligns its depth to them, so little scale inconsistency is left to correct and the match-based step mostly fits noise. The benefit claimed for the method concerns SLAM / monocular scale drift and the NESTED-GIANT model; neither is tested here.
- **Half of the map is within 5 cm; the rest is a long tail, and recall is the weak side.** P@5 cm 0.527, P@10 cm 0.798; recall@5 cm is 0.599 on the viewed region and 0.359 on the whole region (the whole-region deficit is mostly geometry no keyframe saw: viewed = 57% of the reference). The GT-depth oracle row (PROVIDED depth + GT poses through the same code) reaches P@3 cm 0.978 and F1@5 viewed 0.942, so the metric and the reference are not what limits ScaRF's 3 cm precision (0.326); the gap is real depth / fusion noise.
- **Depth quality depends on the pose input.** AbsRel rises 0.092 (GT poses) -> 0.105 (0.1 m/1 deg) -> 0.142 (0.3 m/3 deg) -> 0.313 (KISS-ICP), delta<1.25 0.902 -> 0.412, while the per-frame median-aligned AbsRel barely moves (0.078 -> 0.090): wrong poses mostly corrupt the depth scale. DA3 receives the poses as conditioning, so pose error is not confined to the fusion step; the decoupling of tracking and mapping is partial in this setup (my inference from the pose-conditioned interface plus these numbers).
- **Noise costs precision, not recall** (Fig. 9b): from GT to 0.3 m/3 deg precision@5 falls 0.527 -> 0.237 while whole-region recall@5 is 0.359 -> 0.353; at 0.1 m/1 deg viewed recall@5 is even slightly higher (0.614 vs 0.599, noise spreads points; within single-run noise). **Chamfer-L1 whole is not monotone in pose noise** (0.449, 0.445, 0.416, KISS 0.602) because it is dominated by the completeness term over unobserved geometry; F-scores and viewed-region Chamfer (0.188, 0.186, 0.208, 0.428) are the usable ones.
- **The KISS-ICP collapse is a pose collapse, not a mapping one**: with the same DA3 depth and scale steps, F1@5 viewed falls 0.560 -> 0.146; the pose input has ATE 2.12 m and path length x1.11 over the mapped keyframes (x1.29 over all frames in `08_baselines`). ScaRF has no mechanism to correct poses in file mode, and the submap scale step is pulled to 0.64-1.55 (std 0.188 vs 0.040): it absorbs pose error as depth scale.
- **Depth is mostly right where it matters**: AbsRel 0.092, delta<1.25 0.902 (mean over keyframes); error grows with range (0-2 m: 0.067 | 2-4 m: 0.046 | 4-6 m: 0.072 | 6-8 m: 0.102 | 8-12 m: 0.160 | 12-20 m: 0.170 | 20-40 m: 0.324 | 40-100 m: 0.668); the frame scale is ~neutral on AbsRel (0.094 raw vs 0.092).
- **Error is concentrated** (Fig. 10, DERIVED class labels): large surfaces are accurate (building 4.5 cm, ground 4.6 cm median), thin or small objects and points without a nearby semantic surface are not (unlabelled (id 0) 51.7 cm; post 24.3 cm; no semantic pt < 5 cm 19.2 cm; hitchpost 17.9 cm), plus a few 2 m cells (Fig. 10c). Three of the four worst depth keyframes are glazed windows: the GT depth sees through the glass into the room, DA3 predicts the pane (identified by looking at the images; the fourth is a close wall/door). Failure videos: `failure_cases.mp4`.

## 7. Assumptions and limitations
- One trajectory, one run per configuration, no seeds: F1 differences of ~0.02 between the three GT-pose rows are indicative only. The perturbation is i.i.d. per frame (not a random walk), which is harsher for local fusion than a smooth drift of the same size.
- DA3-BASE, not the default NESTED-GIANT; no sky output. GPU was shared: wall times are contended and not comparable to a benchmark; peak GPU = torch `max_memory_allocated` during mapping only.
- Map points beyond 12 m of the trajectory are not scored (the reference does not exist there); thin / far structure is therefore largely outside the metric. The oracle row shows that the reference and the depth/reference mismatch leave a precision@3 cm of 0.978, i.e. they are not the limiting factor.
- `viewed` completeness uses a depth-test visibility with a 0.15 m tolerance; the label-transfer classes (Fig. 10b, `error_by_class.csv`) are DERIVED and only reliable where the official semantic and RGB clouds coincide (< 5 cm).
- The submap before / after clouds are the dumped every-8th-point samples (`submaps.npz`) thinned to <= 30,000 points per submap for the error statistics; the global-cloud metrics use all points. The "before" cloud has submap scale 1 but keeps the frame scale; in the online pipeline the submap step is also run on the latest 3 submaps during the sequence, so the "scale pass" morph in `demo.mp4` is a reconstruction from the dumps, not a recording.
- The covisibility graph shown comes from the first run (`out/`), identical configuration to `gt_main`; the ablation runs did not dump their graphs.
- Stage-ribbon timing in `demo.mp4` is schematic; geometry, images and numbers are real.
- Loop closure is not part of this experiment; no claims are made about ScaRF with a live SLAM front end.

## 8. Reproduce
```
cd /home/arman/project/slam_paper/tartanground/06_scarf_slam
python3 scarf_analysis.py            # all runs (~20 min on a loaded CPU) -> deliverables/*.csv, cache/   (per run: python3 scarf_analysis.py <run>; then --merge)
python3 scarf_report.py              # figures/*.pdf|png and this file
python3 scarf_videos.py demo         # also: gt_comparison | ablation | failure_cases  (--qc i,j,k renders single frames to PNG)
```
Experiment outputs (not modified): `runs/scarf_slam/e/<run>/` and `runs/scarf_slam/NOTES.md`.

## 9. Files
`demo.mp4`, `gt_comparison.mp4`, `ablation.mp4`, `failure_cases.mp4` (1920x1080 H.264 yuv420p, 10 fps); `metrics.csv` + `metrics_definitions.csv`; `per_keyframe_depth.csv`, `depth_by_range.csv`, `per_submap.csv`, `per_link.csv`, `error_by_class.csv`, `f_curves.csv`; `figures/fig1..fig10` (pdf + png).
