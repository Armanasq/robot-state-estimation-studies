# SG-ODOM v2 visualisations (module 07_sg_odom)

Baseline to beat: the v1 files in `../` (flat matplotlib panels + Open3D renders). v1 is untouched. Numbers everywhere come from `../evaluation.md` / `../metrics.csv` (config P unless a panel says Q or R). Nothing was downloaded, no ROS / GTSAM was re-run, `common/` and `runs/` were not modified. Everything uses the dumps already on disk (`runs/sg_odom/out`, `runs/sg_odom/viz/common`).

## Files
| file | what it is |
|---|---|
| `interactive.html` (8 MB) | ONE offline file, plotly.js embedded. 3D scene (orbit / zoom): ground truth, gated and ungated estimate (tube = identity colour or error heat), drift curtains, accepted / never-accepted footfalls, schematic kinematic robot at the slider time with foot colour = gate decision, measured force arrows and reference foot-velocity arrows; time slider + play; linked 2D plots (error, gait diagram, gate internals for a chosen foot, foot speed in the contact sets) whose cursor follows the slider (click a 2D plot to jump); layer toggles; camera presets (overview, follow robot, top); side panel with provenance table (PROVIDED / DERIVED / ESTIMATED / UNAVAILABLE), results table, metric definitions, limits. |
| `cinematic_demo.mp4` | 62 s. Intro, the gate in action (follow shot, gait diagram, gate internals, counters), slow motion at touchdown (LF, 40.0 - 40.8 s: a rejected touchdown and a held moving foot), drift of gated / ungated / GT as tubes + error curtains, result card. |
| `cinematic_gt_comparison.mp4` | 60 s. Estimate ghosts next to the ground-truth robot with error vectors and error-coloured tubes, error along the run, foot velocity in contact (reference vs each arm's estimate), the stationary start (anchored, no alignment), summary. |
| `cinematic_ablation.mp4` | 62 s. Split screen gate ON / OFF with an identical camera (two renderers), slow motion at touchdowns the gate removes, drift in the same camera, ATE / RPE bars for P / Q / R, contact-sample decomposition (robot flag x gate decision). |
| `cinematic_failure_cases.mp4` | 47 s. (1) true stance rejected at the authors' 110 N, (2) moving foot held by the gate (LF 40.61 s, slow motion 0.02x), (3) both arms drift before the first contact update, (4) start-up configuration (native bias estimate, repo defaults log 0 trajectory rows). |
| `figures/fig_v2_1..5_*.pdf/png` | 5 multi-panel figures, 7.2 in wide, vector PDF + 300 dpi PNG: overview and qualitative, quantitative (bars with 95 % block-bootstrap intervals), mechanism, ablation and gate behaviour, failure analysis. |
| `results.rrd` | **NOT produced.** Rerun is not installed. |

Scripts (module dir, `python3 -I`): `sg_v2_data.py` (data layer), `sg_v2_gfx.py` (filament renderer, meshes, overlay), `sg_v2_scene.py` (scene + cards), `sg_v2_video.py` / `sg_v2_videos.py` (timeline, storyboards, encode), `sg_v2_figs.py`, `sg_v2_html.py`.

## How the videos are made
Open3D 0.19 filament, offscreen EGL, 3840x2160 per frame (ablation: two 1920x2160 renders side by side), PBR lit materials, sun + image-based ambient light, ambient occlusion, soft shadows, anti-aliasing, area-downsampled to 1920x1080, H.264 yuv420p, 30 fps, crf 17. Backdrop = vertical gradient + fading ground grid + vignette. Inset cards = rounded, drop shadow, translucent over a blurred copy of the hero image. Camera: smoothed follow anchors, orbits with smootherstep easing, fly-in / dip-to-black transitions between chapters; callout leader lines are anchored to 3D points through the projection matrices. Tubes (GT, gated, ungated) and drift curtains are prebuilt in 2 s chunks and revealed by time. Slow motion (0.02x - 0.12x) is a time warp of the same data and is labelled on screen.

## What is interpolated / downsampled / schematic (all also stated on screen or in the file)
- 30 fps is a display rate. The 400 Hz robot state (pose, joints, forces, flags) is lerp / slerp-interpolated between samples; estimate poses (log of the node) are interpolated linearly; the 10 Hz ground truth is used only for the error metrics.
- The robot is a **schematic** (box chassis, capsules and joint cylinders per link) from the `/tf_static` link offsets and the provided joint angles; body width / height are chosen, not measured. There is no URDF / mesh.
- Estimate ghosts use the estimated base pose with the PROVIDED joint angles.
- Trajectory tubes in the "fine" shots lie on the ground (display only); errors are computed from the true 3D positions.
- Estimates are SE(3)-aligned to GT with one fit over the whole run, so "error now" is retrospective. The stationary-start shots use a start-anchored estimate instead (stated).
- Interactive HTML: 3D data at 20 Hz of the 400 Hz series, 2D series at 100 Hz; robot geometry is recomputed in JS from pose + joint-derived link points.
- Figures: error bars are 95 % block bootstraps over time windows of the single deterministic trajectory, not seeds. No contact ground truth exists ("true stance" = flag closed and reference foot speed < 0.1 m/s).

## Honest defects
- `interactive.html` was rendered in headless Chrome (software WebGL) to check the layout, the 3D scene, the follow camera and the linked plots (screenshots); it was not used interactively. In headless runs a scene update issued late (a timer after load) did not redraw the 3D canvas while synchronous updates did; I believe this is a headless timing artefact (Plotly restyle worked in every synchronous test) but it is unverified in a real browser. The follow camera zooms the axis ranges onto the robot and re-fits every 4th frame while playing.
- The robot schematic is small in the aerial / overview shots; the foot-velocity arrows are short (about 1 m per m/s) and nearly invisible for stance feet (that is the point, but they are easy to miss).
- Footfall discs and pulses use lit transparent materials (the unlit transparent material of this Open3D build crashes), so their colours are slightly shaded.
- Callout and caption text overlaps a card in a few frames of the split-screen chapters when the robot is near the card edge; the gait diagram window is 6 s, gate internals 1.6 s.
- The error-coloured tubes use magma 0 - 3 m (gt_comparison) and 0 - 2 m (summary overview): the gated arm is almost uniformly dark purple by design.
- Ablation chapters 4 / 5 are chart cards over a dimmed 3D overview; the 3D part is not the hero there.
- One trajectory, deterministic: the ratios (0.12, 0.22, 0.22) are not statistics; the gate -> ATE causal link is not isolated (no oracle arm).
