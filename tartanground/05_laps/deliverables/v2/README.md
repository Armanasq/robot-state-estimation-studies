# LAPS v2 visualisation upgrade (module 05_laps)

v1 files (`../*.mp4`, `../figures/`) are untouched and are the baseline. Everything here is built from cached results of the LAPS runs (no training re-run, no downloads, no GPU use): `cache/snap/*` (mesh snapshots, per-vertex and per-reference-point errors), `runs/laps/*/dumps` (replay pool, uncertainty, SDF slices), `cache/*.csv`, `deliverables/metrics.csv`. Numbers are those of `../evaluation.md`.

**Rerun recording (`results.rrd`): not produced.** The Rerun SDK was not installed, so no recording was made.

## Files
| file | what it is |
|---|---|
| `interactive.html` | one offline file (plotly.js inlined, ~30 MB): orbit/zoom 3D scene of the 40 snapshots with a slider and play button; layers: mesh (error vs reference / early region / height), GT trajectory, robot, replay pool (colour = insertion age), horizontal and vertical SDF slices, reference points coloured by distance to the mesh, early-region points lost between frame 104 and the end; run selector (LAPS / random retention / threshold 50); linked plots with a cursor that follows the slider (F/P/R, early-region persistence, pool composition, log histogram of the uncertainty score against the ceiling 100 and the shipped threshold 980, GPU memory); side panel with provenance (PROVIDED / DERIVED / ESTIMATED / UNAVAILABLE), metric definitions, findings. |
| `cinematic_demo.mp4` | mapping run with mesh growth, SDF slices with zero level set, replay pool (age colours, early samples bright, density floor), dead uncertainty threshold against the real score distribution, result card. |
| `cinematic_gt_comparison.mp4` | accuracy close-ups on the error-coloured mesh, completeness on the reference cloud with a sweep, LAPS vs random retention through a wipe from the same camera, caveats card. |
| `cinematic_ablation.mp4` | four arms on one stage (early region bright), glowing lost early points, persistence curves with cursor, seed dot-plot, GPU-memory bars. |
| `cinematic_failure_cases.mp4` | five failure cases with diagnoses: dead threshold (A/B identical meshes), sparse rings, beam coverage by height, who recalls what (LAPS vs random), lost early points. |
| `figures/fig1..fig6_*.pdf/png` | six 7.2 in wide figures (vector pdf + 300 dpi png): overview/qualitative, quantitative, replay pool, uncertainty dead code, ablation/forgetting, failure analysis. Okabe-Ito palette. |

Videos: 1920x1080, H.264 yuv420p, 30 fps, rendered with Open3D filament (EGL offscreen; sun light, image-based ambient light, ambient occlusion on, anti-aliasing by rendering at 1.5x = 2880x1620 and area downsampling), glass inset cards, callouts anchored to projected 3D points, counters, scrubber with event markers, chapter cards. Scripts: `laps_v2_engine.py`, `laps_v2_world.py`, `laps_v2_videos.py`, `laps_v2_make.sh`, `laps_v2_html.py` + `laps_v2_page.html`, `laps_v2_figures.py`.

## What is interpolated, downsampled or schematic
- **Interpolated:** the 10 Hz poses are interpolated to 30 fps (cubic spline for position, slerp for rotation); stated on screen in every video. Cameras follow planned PCHIP paths.
- **Not interpolated:** meshes, pools and SDF slices exist only at the 15-frame snapshots (frames 14, 29, ..., 584, final 588) and are shown as such (newly mapped geometry flashes white for 0.35 s in the demo; no morphing between meshes).
- **Downsampled:** video meshes are the 100k-triangle decimations of the snapshots (cropped to 13 m around the trajectory); the pool cloud is a random 300 k subset of the dump (70 k drawn in video); reference clouds 300-380 k of 2.49 M points; HTML meshes ~9k triangles, pool 9 k points, reference 25 k points, SDF slices every 3rd cell (0.3 m).
- **Schematic:** robot glyph (box + sensor puck), the gold field-of-view rays (+-15 deg), range circles; the island layout of the ablation video (four maps shifted by 25 m on one stage, geometry unchanged); the white A/B toggle in failure case 1 states the byte-level `cmp` result (40/40 identical), it is not a rendering difference.
- Values on the range/height/observation bars come from `evaluation.md` section 4.6 (and are recomputed in fig 6 from cached features); persistence confidence intervals are the 2 m block-bootstrap values of `evaluation.md` section 4.2.
- Mesh colour = distance to the PROVIDED official reference (DERIVED); poses are GT, so only mapping error is shown.

## Honest list of defects
- The interactive HTML was rendered once in headless Chrome (software WebGL) and screenshotted: it loads and draws; it was not exercised by hand in a desktop browser (hover texts, play button, and SDF surfaces with blank cells are only script-checked).
- Rendering was done under heavy shared CPU load at 1.5x supersampling with shadows off (time budget); thin geometry can still shimmer slightly, and floor grid lines at the horizon alias a little.
- The mesh crop (13 m) cuts the far fringe of the 40 m sliding-window map; the floor shows block-shaped holes where the SDF grid is unmapped (real, not an artefact of the renderer).
- Vertical SDF slice is 90 % blank (unmapped), so it reads as a few fragments; the horizontal slice is clearer.
- In the ablation video 'sampling off' repeats the LAPS map (byte-identical meshes, labelled as such); 'random + sampling off' is omitted for the same reason with random retention.
- Camera in some demo/failure shots passes close to walls (the building is single-sided shells from inside).
- No Rerun recording (cancelled).
