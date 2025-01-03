# LAPS on TartanGround P0000: evaluation

## 0. Key findings (read first)
1. **The uncertainty-driven sampling of the released LAPS is dead code in the shipped configuration.** `utils/data_manager.py::get_batch` flags a voxel as uncertain when `1/(sum_xyz (d sdf/dx)^2 + 1e-2) > 0.98e3`; that score is at most 100 by construction (the ceiling is reached where the gradient vanishes). Over all 39 dumps the maximum score was 100.0 and the fraction of the pool above 980 was 0.000 %. The branch never fires, so switching sampling off gives the **same meshes: 40/40 snapshot/final meshes byte-identical** (`cmp`), and likewise random retention with and without sampling (40/40). (V: code read and measured; Fig. 4, failure_cases.mp4 section 1.)
2. With the threshold lowered to 50 (our extra run, sampling really active for at most 4.0 % of the pool) the F-score@10 cm is 0.687 (seed 42) against 0.664 for LAPS, but across repeat seeds LAPS spans 0.650-0.680 and T50 spans 0.679-0.765: **not distinguishable** (H2).
3. **Reliability-based retention does not measurably reduce forgetting on this sequence** (H1 not supported): random retention scores within 0.007 of LAPS on every precision/recall/F value, the paired difference in early-region persistence is +1.08 points (95 % spatial-bootstrap CI [-1.65, +4.04]), and the F-score@10 cm difference (-0.001) is far below the seed spread (0.030 over three LAPS seeds). Likely reasons, none of which is proven: the sequence is short (589 scans, 111 m) and revisits only a small area, so **catastrophic forgetting may simply not occur here**; the pool dumps show retention changes the age composition of the pool by only 0.50 % (L1 share difference); and the retention weight is nearly degenerate on this 16-ring data (section 4.4).
4. The dead branch is **not free**: the runs with `active_sampling=True` (LAPS, random retention, T50) hold 1.57 GiB of GPU memory at the end and peak at 2.94 GiB, against 1.24 / 2.62 GiB with sampling off, for byte-identical meshes (the branch deep-copies the hash grid and decoder to evaluate the score). Memory is a deterministic quantity; run times of these arms are not comparable (shared machine, section 4.5).
5. Absolute scores are dominated by the 0.1 m marching-cubes resolution and by LiDAR coverage, not by the memory mechanism: the same model with a 0.05 m mesh reached F@10 cm = 0.810 (recall 0.772) against 0.664 (earlier run, `metrics_res005.json`, seed 42, V).

## 1. Objective and what was tested
LAPS (github.com/dongjae0107/LAPS) trains a hash-grid SDF network online from LiDAR scans. Its claimed contribution is a **reduction of catastrophic forgetting** through (a) a replay pool that keeps, per 0.3 m voxel, at most `tau = 256` samples chosen by a weight (expected squared supervision error, `sigma_dist^2 + bias_ang^2`) and (b) uncertainty-driven batch sampling. This experiment runs the repo unchanged on TartanGround P0000 (589 scans, 10 Hz, 111.5 m) with GT poses, extracts a mesh every 15 frames, dumps the pool, and measures reconstruction quality, forgetting of the first 100 frames' region, memory and runtime, against the official reference geometry.
Code read (V): `utils/data_manager.py::update_pool` sorts the pool by `(voxel key, weight)` in **descending** order and keeps the first `tau` per voxel, i.e. it keeps the samples with the **largest** weight; the code comment says "keep most uncertain samples". Whether the paper calls this "most reliable" was not checked (the paper was not read here); the sign is as coded.

## 2. Protocol
- Input: 589 scans (x y z only, no intensity or time), GT poses (frame-0 LiDAR world), config `runs/laps/laps_tartanground.yaml` (max_range 40, voxel 0.05, truncation 0.3, 15 iterations, mesh resolution 0.1 m, `tau` 256). Seed 42 for all main arms; repeat seeds 1 and 2 (LAPS and T50) without snapshots.
- Arms: `LAPS` (shipped), `random retention` (weights replaced by `randn`, the repo's own commented-out ablation line), `sampling off` (`active_sampling=False`), `random retention + sampling off`, `T50` (score rescaled so the repo's 980 test fires at 50; our wrapper `runs/laps/run_laps_probe.py`, repo unchanged). The wrapper also copies `update_pool` verbatim to record each sample's insertion frame, and dumps (every 15 frames) a random 300k subset of the pool (positions, weights, labels, insertion frame, uncertainty), the complete per-frame insertion histogram, and SDF slices.
- Metrics (definitions in `metrics_definitions.csv`): mesh -> area-uniform samples; precision@X = share of samples (within 12 m of a pose) within X cm of the reference; recall@X = share of reference points within X cm of a mesh sample; F = harmonic mean; accuracy/completeness distances; Chamfer-L1. Forgetting: persistence@10 cm of the early region (reference points whose nearest pose is among frames 1-100) between the snapshot at frame 105 and the end; plus the continual-learning forgetting over 10 trajectory-age bins. Bootstrap CI: 2 m block bootstrap over reference points (300 resamples; it covers region sampling, **not** run-to-run variation).
- Evaluation noise: the two byte-identical meshes (`laps_probe`, `ablation_sampling`) score F@10 cm 0.6637 and 0.6636 (random mesh sampling), i.e. about 1e-4.

## 3. Provenance
| item | status | note |
|---|---|---|
| LiDAR scans (x y z, 16 distinct elevation rings, 2 deg apart) | PROVIDED | measured: 16 rings in scans 0/100/300/500 (the project page says 32-beam; the data show 16 elevation values) |
| poses | PROVIDED | GT, no noise: only the mapping error is measured |
| reference geometry | PROVIDED | official global RGB cloud (2,489,582 points within 12 m) |
| 12 m observable region, age bins, early region (nearest pose < 100), input-support / observation counts / local PCA | DERIVED | computed here from provided data |
| SDF network, meshes, replay pool contents | ESTIMATED | LAPS internals |
| uncertainty scores | ESTIMATED | **not exported by LAPS**: our wrapper evaluates the repo's own score on the pool voxels and dumps it |
| pool arrays | ESTIMATED (subset) | random 300k of up to 12.4 M samples; only the per-frame insertion histogram covers the full pool |
| uncertainty from LAPS natively, GT uncertainty, results.rrd | UNAVAILABLE | Rerun is not installed and was not downloaded, so no `results.rrd` was produced |

## 4. Results
### 4.1 Reconstruction quality (final meshes, official reference; `metrics.csv`)
| run | description | seed | retention | sampling flag | thresh | P@5 | R@5 | F@5 | P@10 | R@10 | F@10 | accuracy mean / median (cm) | Chamfer L1 (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| laps | LAPS (reliability retention, shipped config) | 42 | reliability | on | 980 | 0.621 | 0.475 | 0.538 | 0.767 | 0.585 | 0.664 | 6.9 / 3.2 | 0.271 |
| randret | random retention | 42 | random | on | 980 | 0.615 | 0.479 | 0.539 | 0.760 | 0.591 | 0.665 | 7.0 / 3.3 | 0.253 |
| sampoff | uncertainty sampling off | 42 | reliability | off | 980 | 0.621 | 0.475 | 0.538 | 0.767 | 0.585 | 0.664 | 6.9 / 3.2 | 0.271 |
| randboth | random retention + sampling off | 42 | random | off | 980 | 0.614 | 0.479 | 0.538 | 0.759 | 0.591 | 0.664 | 7.0 / 3.3 | 0.253 |
| t50 | LAPS, uncertainty threshold 50 (sampling active) | 42 | reliability | on | 50 | 0.633 | 0.493 | 0.554 | 0.782 | 0.613 | 0.687 | 6.7 / 3.2 | 0.211 |
| seed_T50_s1 | seed run | 1 | reliability | on | 50 | 0.676 | 0.565 | 0.616 | 0.838 | 0.704 | 0.765 | 5.7 / 2.9 | 0.143 |
| seed_T50_s2 | seed run | 2 | reliability | on | 50 | 0.651 | 0.479 | 0.552 | 0.802 | 0.588 | 0.679 | 6.4 / 3.0 | 0.277 |
| seed_laps_s1 | seed run | 1 | reliability | on | 980 | 0.588 | 0.473 | 0.525 | 0.732 | 0.585 | 0.650 | 7.4 / 3.6 | 0.252 |
| seed_laps_s2 | seed run | 2 | reliability | on | 980 | 0.656 | 0.478 | 0.553 | 0.807 | 0.588 | 0.680 | 6.3 / 2.9 | 0.280 |

Seeds, F-score@10 cm: LAPS 0.664, 0.650, 0.680 (mean 0.665, std 0.015); T50 0.687, 0.765, 0.679 (mean 0.711); random retention 0.665; sampling off 0.664. F-score@5 cm: LAPS 0.538, 0.525, 0.553, T50 0.554, 0.616, 0.552. Fig. 6, Fig. 9, ablation.mp4.
Precision is high (76.7 % at 10 cm) and recall low (58.5 %): the map is accurate where it exists (median 3.2 cm) but incomplete. Fig. 1 and demo.mp4 show the growth; gt_comparison.mp4 shows where.

### 4.2 Forgetting (Fig. 5, ablation.mp4, failure_cases.mp4 section 5)
| arm | early-region recall@10, frame 105 (%) | final (%) | persistence@10 final [95 % CI] (%) | worst-snapshot loss (%) | CL avg forgetting over age bins (pts) | max bin (pts) |
|---|---|---|---|---|---|---|
| LAPS (shipped) | 35.4 | 54.6 | 95.5 [92.0, 97.6] | 5.6 | 4.4 | 41.3 |
| random retention | 36.6 | 55.9 | 94.5 [91.8, 96.5] | 6.4 | 4.0 | 38.2 |
| LAPS, T = 50 (sampling active) | 37.2 | 56.0 | 92.6 [88.4, 95.0] | 8.2 | 4.5 | 37.5 |

Paired differences in persistence (bootstrap): LAPS - random retention +1.08 [-1.65, +4.04] points; LAPS - T50 +3.06 [-1.04, +7.07]. All curves are flat to within a few points, and the early region does not lose the points it had at frame 105 any faster under random retention. The LAPS agent's own forgetting.csv (early-region precision@10 cm drifting from 0.77 to about 0.70 in every variant) agrees qualitatively. Note that lost points are net changes of the surface (later scans re-observe the area from other angles), not proof that the pool forgot.

### 4.3 Replay pool and uncertainty (Fig. 3, Fig. 4, demo.mp4)
- Pool grows to 12.41 M samples (LAPS), 12.40 M (random), 12.40 M (T50); 26.4 % of the final pool was inserted in frames 1-100 (random: 26.5 %). The share of each insertion frame in the pool differs between LAPS and random retention by 0.50 % (L1), survival of the first 100 frames' samples is 73.0 % vs 73.0 %.
- Retained weights have mean 1.074 (ceiling 2); the mean distance of retained samples to their insertion pose is 13.95 m (LAPS) vs 13.94 m (random): the weight ranking selects almost the same sample population as chance.
- Uncertainty score: median 0.43, maximum 100.0, 3.6 % of the LAPS pool above 50 at frame 585; T50 flags 4.03 % at most.

### 4.4 Is the retention weight informative here? (own check, V)
Re-running the repo's normal estimation (`estimate_normals`, radius 0.3, 20 neighbours) and weight formula on scans 0, 60, ..., 540: median |cos(ray, normal)| = 0.007, 90 % of points have |cos| < 0.2 (normals almost perpendicular to the ray, as expected when 20 neighbours lie along one ring), so the angle term is about 0.90 of a mean weight of 0.97 (std 0.27); the range term averages 0.07. The ranking therefore reduces mostly to range plus noise (Spearman rho weight vs range 0.58). (my inference: this is why reliability ranking behaves like random selection on 16-ring data; not tested on other sensors.)

### 4.5 Memory and runtime (Fig. 7; frames.csv)
| arm | mapping wall (s) | mean s/frame | s/frame first 50 / last 50 | peak GPU alloc (GiB) | end GPU alloc (GiB) | final pool (M) |
|---|---|---|---|---|---|---|
| LAPS (shipped) | 416 | 0.71 | 0.54 / 0.79 | 2.94 | 1.57 | 12.41 |
| random retention | 326 | 0.55 | 0.68 / 0.53 | 2.94 | 1.57 | 12.41 |
| sampling off | 288 | 0.49 | 0.51 / 0.47 | 2.62 | 1.24 | 12.41 |
| random ret. + sampling off | 426 | 0.72 | 0.77 / 0.72 | 2.62 | 1.24 | 12.41 |
| LAPS, T = 50 (sampling active) | 176 | 0.30 | 0.48 / 0.17 | 2.94 | 1.57 | 12.41 |

Peak allocated GPU memory is about 2.9 GiB for LAPS and 2.6 GiB for sampling off (the hash tables take about 0.8 GiB; the pool grows to 12.4 M samples). **Wall times are not comparable across arms**: byte-identical runs took 288-426 s because the GPU and CPU were shared with other jobs; the first-versus-last-50-frame ratio is a weak within-run signal at best. Snapshot meshing is excluded.

### 4.6 Where LAPS is poor (Fig. 8, failure_cases.mp4)
- **Input support (H3).** 76.4 % of the reference lies within 10 cm of any accumulated LiDAR return (a ceiling on what any LiDAR map can recall at 10 cm); the mesh reaches 58.5 %. Given a return within 10 cm the mesh recalls 71 %, without one 19 %. 54 % of the missed points do have a return within 10 cm.
- **Observation count.** Reference cells seen by 0 frames are 29 % of the reference (recall 31 %, via the 10 cm voxel approximation and the 3 cm accumulation); cells seen by >= 50 frames: recall 93 %.
- **Range / ring spacing.** Recall by distance to the nearest pose: 0-2 m: 68 %, 2-4 m: 69 %, 4-6 m: 41 %, 6-8 m: 19 %, 8-10 m: 22 %, 10-12 m: 14 %. The 2 deg ring spacing is 10 cm at 2.9 m and 17 cm at 5 m, and recall collapses between 4 and 6 m.
- **Height.** Recall by height z: -1.5..-0.5: 52 %, -0.5..0.5: 85 %, 0.5..1.5: 88 %, 1.5..2.5: 78 %, 2.5..3.5: 80 %, >3.5: 18 %: the +/-15 deg beam (sensor 1.19 m above the floor) never samples the floor within 4.4 m or surfaces above about 3.5 m.
- **Thin structures.** Not worse: recall 65 % for linear structures (8.5 % of points) against 58 % for planar ones (PCA on a 600k reference subsample, cannot resolve structures under ~10 cm).
- **Retention failures.** LAPS and random retention recall nearly the same points (failure_cases.mp4 section 4): there is no spatial pattern where reliability retention wins consistently.
- **Dead code**: section 0, item 1.

## 5. Hypotheses, refutation criteria, verdicts
| id | hypothesis | NOT supported if | evidence | verdict |
|---|---|---|---|---|
| H1 | reliability-based retention reduces forgetting relative to random retention | the paired difference in early-region persistence has a CI that includes 0 or is negative, or the F@10 cm difference is below the seed spread; refuted if reversed beyond the CI | difference +1.08 points, CI [-1.65, +4.04]; F@10 cm 0.664 vs 0.665 with seed spread 0.030 | **not supported on this sequence** (no measurable difference). Not a refutation of the method in general: short, low-revisit sequence |
| H2 | uncertainty-driven sampling improves the map | the T50 - LAPS F@10 difference is within the seed spread, or sampling off equals LAPS | shipped: branch never fires; meshes byte-identical with sampling off. T50 seeds 0.687, 0.765, 0.679 vs LAPS 0.664, 0.650, 0.680 | **not testable in the released configuration (dead code); T50 not distinguishable from LAPS** (T50 mean higher by 0.046, but its own spread is 0.086) |
| H3 | reconstruction accuracy is limited by LiDAR ring sparsity | a majority (> 50 %) of missed reference points have a LiDAR return within 10 cm, or mesh recall given input support is below 80 % | 54 % of misses have a return within 10 cm; recall given support 71 %; but recall collapses beyond 4 m where ring spacing exceeds 10 cm, and the 0.05 m mesh gains 15 F points | **partly supported / mixed**: sparse rings and unobserved surfaces explain about 46 % of the missed points; the rest is model plus 0.1 m mesh-extraction resolution. By the stated criterion (majority with input present) the "mainly" form is refuted |

## 6. Assumptions and limitations
- One trajectory, one environment, 589 scans: the area is small (later poses stay within about 21 m of the early ones) and revisits are limited. Samples farther than 40.3 m from the current pose are dropped by the sliding window; how much of the 27 % loss of early-frame samples (survival 73 %) is due to this window and how much to the per-voxel cap was not separated. Catastrophic forgetting may not occur at all, so H1 is untestable in its strong form here.
- Single seed (42) for every ablation arm; repeat seeds exist only for LAPS and T50 and without snapshots, so forgetting has no seed spread. The bootstrap CI covers region sampling only.
- 16-ring synthetic LiDAR, no intensity, no noise, GT poses: results do not transfer to noisy odometry (LAPS here does not estimate poses).
- Mesh resolution 0.1 m caps recall@5/10 cm; ablations share it so comparisons are fair, absolute values are depressed (0.05 m: F@10 0.810).
- Reference-based metrics: precision only counts samples within 12 m of a pose; the 12 m subset is the observable region by construction, so recall also contains surfaces the sensor never could see (floor near the robot, ceilings).
- The pool subset (300k of up to 12.4 M) and the per-snapshot dumps are random; uncertainty is the wrapper's evaluation of the repo's score at voxel centres of the 0.3 m grid.
- Runtimes are confounded by shared hardware (section 4.5).
- The input-support and observation counts use a 3 cm accumulation and 10 cm voxels (approximations); local PCA uses a 600k reference subsample.

## 7. Reproduction
```
cd tartanground
python3 05_laps/laps_analysis.py          # snapshots (about 30 min on a loaded 32-core CPU), pools, inputs, normals, tables -> cache/, deliverables/metrics.csv
python3 05_laps/laps_report.py            # figures (pdf+png) + cache/report_numbers.json, then evaluation.md
for v in demo gt_comparison ablation failure_cases; do nohup python3 05_laps/laps_videos.py $v > runs/logs/laps_$v.log 2>&1 & done
python3 -m pytest 05_laps -q -o addopts=""
```
Experiments (not re-run here): `runs/laps/run_all_probe.sh`, `runs/laps/run_seeds.sh`. Figures: `deliverables/figures/fig1..fig9`. Videos: demo (mesh growth, replay pool by insertion frame, SDF slices, pool composition, uncertainty histogram), gt_comparison (accuracy and completeness colouring against the reference), ablation (four arms side by side, early region bright, seed dots), failure_cases (five cases).
