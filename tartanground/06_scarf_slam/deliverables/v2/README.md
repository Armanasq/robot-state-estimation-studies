# ScaRF-SLAM on TartanGround P0000: v2 visualisation set

v1 (`../demo.mp4`, `../figures/`, ...) is untouched; everything here is new. Numbers come from `../evaluation.md` / `../metrics.csv` (source of truth); nothing was re-run: all data are the existing dumps (`runs/scarf_slam/e/*`, `cache/`). No downloads were made.

## Files
| file | what it is |
|---|---|
| `interactive.html` | one offline file (plotly.js embedded, ~34 MB): orbit / zoom, time slider + play, submap-scale morph slider, pose-source selector, layer toggles (GT path, submaps with reveal-by-time, covisibility links, reference error heat, map error cloud, estimated path, depth pair), hover numbers, four linked 2D plots whose cursor follows the slider, provenance table, metric definitions |
| `cinematic_demo.mp4` | 1920x1080, 30 fps: establishing shot, given poses > DA3 depth > submaps (follow camera), submap-scale pass (covisibility links, before/after morph, applied vs oracle scales), predicted vs PROVIDED depth as a 3D pair, result on the official reference |
| `cinematic_gt_comparison.mp4` | live evaluation: accuracy (error-coloured map growing), completeness (reference surface coloured by distance to the map, grey = never viewed), P/R curves, oracle row |
| `cinematic_ablation.mp4` | four synchronized viewports (GT / 0.1 m noise / 0.3 m noise / KISS-ICP), then scale optimisation on / frame only / off close to submap 10, then ranking |
| `cinematic_failure_cases.mp4` | worst depth keyframes as 3D pairs, worst 2 m map cells + class errors, the submap-scale failure (morph), the KISS-ICP pose collapse |
| `figures/v2_fig1..5_*.pdf/png` | 7.2 in wide, vector pdf + 300 dpi png: overview + qualitative, quantitative, scale ablation, pose source (bootstrap CIs over keyframes), failure analysis |
| `results.rrd` | **not produced**: Rerun was not installed |

## How it was made
- Engine: `scarf_v2_engine.py` (Open3D filament EGL offscreen, lit materials with sun + indirect light, ambient occlusion, MSAA, supersampled and downsampled with area filtering; vertical-gradient background, soft vignette; rounded blurred translucent cards with drop shadows; callouts anchored on projected 3D points; scrubber; counters). Per-video scripts `scarf_v2_demo.py`, `scarf_v2_gt.py`, `scarf_v2_ablation.py`, `scarf_v2_fail.py`; data access `scarf_v2_data.py`, `scarf_v2_common.py`; assets `scarf_v2_assets.py` (scratch, regenerable); page `scarf_v2_html.py/.js`; figures `scarf_v2_figures.py`.
- Camera paths: clamped cubic splines (zero velocity at both ends), chase camera on a smoothed trajectory, crossfades between chapters (blending two renders), no cuts inside a chapter.
- Colours: Okabe-Ito palette per run; error heat = magma lifted to [0.18, 1], clipped at 20 cm (same scale as the report's error maps).

## Interpolated / downsampled / schematic (all also stated on screen or in the page)
- **Poses interpolated 10 Hz -> 30 fps** (slerp / lerp) for display; the robot marker, frustum and follow cameras use the interpolated pose. Keyframe-level quantities (depth cards, counters) change at keyframe rate (2.5 Hz).
- **Video playback speed**: demo 3x real time over the sequence (58.8 s of data); other videos replay the sequence in 14-20 s.
- **Display surface of the reference is a Poisson mesh made for display only (depth 10 on a 5 cm voxel-thinned copy of the official reference cloud, lowest-density 6% trimmed), not part of the method.** Vertex colours / error values are looked up from the nearest official reference point. Holes in the sand are real data gaps / trimming.
- **Submaps in the demo**: 1.8 M display points (random thinning of the dumped every-8th-point samples, within 7 m of the trajectory; statistics are never computed on the filtered set). Points *appear* when their nearest keyframe of the submap is fused (nearest-camera-centre assignment: display approximation). The scale-pass morph is the exact scaling about each anchor camera with the applied scale (verified to 1.2e-5 m in the report) but the whole pass is a **reconstruction from the dumps, not a recording** (online the step also runs on the latest 3 submaps during the sequence).
- **Maps in the GT-comparison / ablation / failure videos**: final clouds (random 1.0-1.3 M samples of the <= 12 m cloud, ablation / failure videos additionally display only points within 7 m of the GT path), revealed by nearest estimated keyframe. Running precision / recall in the GT video are computed on the revealed points / reference points seen so far (recall uses the final map).
- **Covisibility arcs** are drawn arcs between submap anchors (shape schematic, links and inlier counts real, from `per_link.csv`; graph from the first run, identical configuration to `gt_main`).
- Stage-ribbon highlight in the demo is schematic. Depth-pair clouds use every pixel (videos) or a 32x32 grid per keyframe (HTML).
- **HTML downsampling**: submaps 2,400 pts each (scale-1 points; exact per-submap scale applied in the browser), reference heat 90k of 2.49 M, map 60k per run, depth pair 32x32 per keyframe, 589 poses at 10 Hz (no interpolation).
- Pose-source viewports show Sim(3)-aligned estimated paths (the alignment used by the metrics).

## Provenance and honesty
PROVIDED: poses, depth, reference. DERIVED: 12 m region, viewed mask, class labels, error maps, oracle scales. ESTIMATED: DA3 depth, ScaRF clouds and scales, KISS-ICP poses; ESTIMATED (synthetic): noisy poses. File mode: **no loop closure, poses never change**. One run per row, no seeds: F1 differences of 0.02-0.03 are indicative only; error bars exist only where data allow them (bootstrap over 146 keyframes for depth AbsRel in fig 4c). H1 (scale step helps) is shown as REFUTED, as in `../evaluation.md`.

## Honest defects / open points
- **Not opened in a browser.** The HTML was validated by building it, checking the size, `node --check` on its script, a node harness that executed all its event handlers against a stub Plotly (no exceptions), and a `kaleido` static export of the python-built 3D figure (submaps + links) that renders. Interactive look and feel and WebGL performance with 48 traces were not seen.
- **Glass-window diagnosis**: `../evaluation.md` says the PROVIDED depth sees through the glass and DA3 predicts the pane. In the pixels with > 50% error measured here from the dumps, the DA3 depth is *larger* than the PROVIDED depth (frame 100: GT median 1.0 m, DA3 2.6 m; frame 80: 1.3 vs 2.0 m; frame 68: 1.1 vs 2.2 m). The mixed mask does not settle the mechanism; the videos show the report's text as "by inspection" next to these numbers and do not assert a direction.
- Rendering is Open3D filament point splats and a Poisson display surface, not a photoreal render; far-field depth noise (sky and far surfaces) remains visible in error-coloured clouds even after the 7 m display filter in some shots.
- Supersampling is 1.5x (2880x1620 -> 1920x1080) rather than 2x because the GPU / CPU were shared with other jobs and 2x was roughly 2.5x slower; point sizes are scaled accordingly. Ground grid lines can show through the sand as dark streaks near the horizon in some demo / GT / ablation shots (removed in the failure video).
- The demo's `submap` callouts can overlap arcs; fades are shortened relative to a 84 s edit because the video was compressed to 66 s.
- Rerun recording: not produced (cancelled).
