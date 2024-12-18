# FoundationVIO v2 visualisations (P0000, HQWesternSaloon)

v1 files (`../*.mp4`, `../figures/`) are untouched. Numbers come from `../evaluation.md` / `../metrics.csv` (SE(3) alignment, scale fixed to 1; Sim(3) only reads the scale).
Scripts (module dir): `fvio_v2_prep.py` (caches), `fvio_v2_engine.py` / `fvio_v2_world.py` (renderer + overlay toolkit), `fvio_v2_video.py` (4 storyboards), `fvio_v2_html.py`, `fvio_v2_figs.py`.

## Files
| file | what |
|---|---|
| `interactive.html` | one offline file (plotly.js embedded, ~10 MB). Orbit/zoom 3D scene, time slider + play, layer toggles (GT, estimate with error colour, reconstruction, reference scan, factor graph, error whiskers), run selector (5 runs), cloud/reference colour modes (true colour, distance to reference, coverage heat), hover values, four linked plots whose cursor follows the slider, a before/after metric-scale morph slider per batch, provenance table, metric definitions. |
| `cinematic_demo.mp4` | scale recovery: model-unit batch clouds inflating to metres (before_after dumps, with S and error counters), fusion over time with IMU ribbons, schematic 3D factor graph, result card. |
| `cinematic_gt_comparison.mp4` | SE(3) alignment morph (slerp/lerp, scale fixed to 1), error-coloured tube with whiskers, per-frame callouts and plots, reconstruction accuracy on the cloud and coverage heat on the official reference scan. |
| `cinematic_ablation.mp4` | IMU vs no-IMU, same images and camera, wipe comparison; five-variant bars (consumer-IMU test marked uninformative); per-batch scale. |
| `cinematic_failure_cases.mp4` | batch 0 (start-up), batch 11 (slow turn at the loop-closure match), batches 30-31 (loop-closure over-estimate) in slow motion, with diagnosis; per-batch pattern and correlations. |
| `figures/fig1..fig6` (pdf + png 300 dpi, 7.2 in) | overview, metric scale, quantitative, ablation, failure analysis, reconstruction. |

## How it was made
Open3D filament, EGL offscreen, sun + IBL + ambient occlusion, reference scan as lit splats, tubes as meshes with a translucent glow copy, rendered at 1.5x (2880x1620) and area-downsampled to 1920x1080; overlays (rounded blurred cards, callouts anchored by projecting 3D points, scrubber, chapters) drawn at 2x and area-downsampled; H.264 yuv420p, 30 fps, CRF 16. Camera paths are clamped cubic splines through keyframes; slow motion is a monotone time remap.

## Interpolated / downsampled / schematic (also stamped on screen)
- Poses are 5 Hz (estimate) and 10 Hz (GT); displayed at 30 fps by cubic-spline positions and slerp rotations. Camera images are the nearest provided frame (10 Hz), not interpolated.
- Reference scan: 4 cm voxel, region within 12 m of the path, upper storey clipped (z > 3.4 m) for display; HTML shows 28k of 955k points.
- Reconstruction clouds: 12 cm voxel display subsample keeping the first frame that saw each voxel; HTML uses <= 30k random points. Their per-point distances are voxel-weighted (median 0.81 m for IMU + LC) and differ from the point-weighted evaluation figure (0.36 m, evaluation.md); on-screen numbers are the evaluation.md ones.
- Before/after morph: "before" = model-unit cloud rigidly fitted to GT positions (as in v1 Fig. 6), "after" = metric cloud; the Sim(3) between them is exact (residual 0.000 m, scale = 1/S for all 6 logged batches); the video colour switches from before-error to after-error colouring at the half-way point. HTML morph blends corresponding points linearly. Only the 6 logged batches (0, 6, 12, 18, 24, 30) exist.
- Factor graph: SCHEMATIC from logged factor counts and loop-closure events (batch nodes at GT position of the batch mid-time lifted 4.7 m; IMU / visual / scale-scale strands; loop-closure arcs), not the GTSAM graph.
- IMU ribbons: height = |yaw rate| (smoothed), colour = |accel| of the PROVIDED but synthetic IMU.
- Reconstruction coverage heat uses the full-run cloud; it does not grow over time.

## Not done / cancelled
- `results.rrd` (Rerun) was not produced (the Rerun SDK was not installed).
- HTML was validated with headless Chrome (software GL) screenshots and a console check, not interactively; slider/play/dropdown behaviour is untested by hand.
- Per-factor residuals and rejected loop-closure candidates are not recorded by the repo: UNAVAILABLE.

## Honest defects
- Render quality is 1.5x supersampling rather than 2x (time budget on the shared GPU).
- Point splats are square sprites: the far reference ground looks speckled; the estimated clouds are small (the estimate covers only 65 % of the path length), so they are less prominent than the scan.
- The estimate, after SE(3) alignment, lies several metres from GT (ATE 2.91 m); parts of it are hidden behind the building walls in some camera angles.
- Callout cards can cover parts of the 3D scene; sizes were checked on extracted frames only.
- One trajectory, one run per configuration; bootstrap intervals (batches/frames) are indicative, not seed variance. The synthetic IMU makes the consumer-grade IMU test uninformative.
- The ablation video renders two scenes and blends them with a moving seam; clouds on the no-IMU side are the repo outputs of the no-IMU run.
