# DRS-VPT v2 visualisations (module 04_drs_vpt)

Data basis: the existing run only (no method re-run, no downloads): `runs/drs_vpt/{metrics.json,internals.pkl}`, `deliverables/metrics.csv`, `deliverables/evaluation.md`, the PROVIDED TartanGround P0000 images / scans / depth / poses. v1 files are untouched. Numbers are the ones in `evaluation.md` (n = 295, paper protocol): recall 48.1 % -> 69.5 %, strict recall 0.0 % -> 38.3 %, median error 0.639 m / 4.97 deg -> 0.179 m / 0.75 deg.

## Files
| file | what |
|---|---|
| `interactive.html` | one offline file (plotly.js inlined, no CDN/server). Tabs: registration scene (3D, orbit/zoom, frame slider + play, layer toggles: scan, GT, transformer, L0, L1, final, error vectors, scan colour = depth / model confidence / depth agreement), path map (3D), error space (3D, stage slider morph), recall landscape (3D, blend slider), atlas of all 295 tiles (click selects the frame). Linked 2D plots: RTE/RRE per stage along the sequence with a cursor following the slider, confidence-vs-error scatter with the current frame ringed, image panel with the scan projected by every pose (hover = pixel + depth). Side panel: provenance table (PROVIDED / DERIVED / ESTIMATED / UNAVAILABLE), metric definitions, headline numbers. |
| `cinematic_demo.mp4` (78 s) | hero registration of image frame 176 (transformer proposal, three alignment levels, confidence glow), 295-tile registration atlas, 3D path map with the two failure regimes |
| `cinematic_gt_comparison.mp4` (50 s) | three cases (frames 252, 150, 122): GT vs transformer vs final frusta, scan projected with GT and estimate, depth-agreement map, measured numbers, summary table |
| `cinematic_ablation.mp4` (48 s) | error-space morph through the four stages (3D), recall landscape surface (transformer -> full), refinement flow field with CDFs and gained/lost frame counts |
| `cinematic_failure_cases.mp4` (55 s) | rotation flip (frame 570), close wall (88), open field (126), translation failure (330), each with diagnosis; confidence as failure detector |
| `figures/fig1..fig6_*.pdf/png` | 7.2 in wide, vector pdf + 300 dpi png: overview + qualitative, quantitative, ablation, failure analysis, path/regimes, detector + GT-independent validation |

Videos: 1920x1080 H.264 yuv420p 30 fps. Open3D filament (EGL offscreen, lit materials, AO, soft shadows) rendered at 3840x2160 and area-downsampled; picture-in-picture cards with blurred backing and shadow; Catmull-Rom camera paths; callouts anchored on projected 3D points; bottom timeline. Scripts: `drs_v2_engine.py`, `drs_v2_scene.py`, `drs_v2_videos.py`, `drs_v2_cases.py`; HTML: `drs_v2_html.py` + `drs_v2_html_template.html`; figures: `drs_v2_figures.py`; shared data layer `drs_v2_data.py`.

## What is interpolated, downsampled, schematic
- **Interpolated (video only):** the method logs 4 poses per frame (transformer, L0, L1, L2). The 30 fps motion between them is slerp (rotation) + lerp (camera centre) and the counters between stages are linear; stated on screen. Error-space and flow-field motion in the ablation video is interpolation in log space between logged stage errors. The HTML shows logged values only.
- **Display-only colouring:** scan colours "through the image" project the PROVIDED image onto the scan with the current pose; "confidence" colouring transfers the confidence of the nearest model point to each scan point (nearest-neighbour). Neither is part of the method.
- **Downsampled:** HTML: scan randomly reduced to <= 2500 points per frame (radius < 30 m), images 320 px JPEG, atlas tiles 52 px, context cloud 7000 points; videos: scan shown within 24-26 m of the sensor. File size 21 MB.
- **Schematic / display aids:** ground plane texture, frustum image planes (drawn at 1.2-1.4 m, not to scale of the real FOV pyramid length), light curtains over the regime frames, the pipeline box diagram in Fig. 1a. The path-map context cloud places the PROVIDED scans with the PROVIDED poses, ground splats removed (display only).
- **Derived ground truth:** extrinsic [R|0] derived from dataset conventions (validated: 88 % of projected points within 10 cm of PROVIDED depth, median over frames). Estimates are never used as ground truth.

## Honest defects / limits
- `results.rrd` (Rerun) was **not produced** (the Rerun SDK was not installed).
- `interactive.html` was **not opened in a browser** (none available). Checks done: the page JavaScript was run headless in node against stubbed DOM/Plotly for frames 5/88/294 in all colour modes and all 3D tabs (no exceptions); the resulting figure JSON for 7 plots was re-validated by Plotly's python schema and exported with kaleido to PNG. Real-browser behaviour (WebGL, hover, play) is untested.
- Statistics are over frames of one trajectory in one environment; there are no repeated-seed runs, so the bootstrap CIs in the figures resample frames only. The AUC of the confidence detector (0.88) was computed here from `metrics.csv` and is not in `evaluation.md`.
- Failure diagnoses tagged "(my inference)" in the failure video are hypotheses (untested): ground-ring symmetry for flips, plane ambiguity at close walls.
- Fig. 5a shows regime rings; the close-wall ring colour (magenta) coincides with the rotation-flip marker colour (legend of the ring colours is in this README: orange ring = open field, magenta ring = close wall).
- Rendering is CPU/EGL on a shared machine; small temporal shimmer of 1-2 px splats is possible because points are rendered as screen-space squares at 2x and downsampled.
- The model weights, GPU inference and the original `internals.pkl` were not touched.
