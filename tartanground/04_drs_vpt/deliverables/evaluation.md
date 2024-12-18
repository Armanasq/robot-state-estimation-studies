# DRS-VPT on TartanGround P0000: evaluation

## 1. Objective and what was tested
DRS-VPT (Fu and Fallon, arXiv 2609.12557, github.com/ori-drs/drs-vpt) estimates the camera pose relative to an existing LiDAR scan or point cloud **without an initial pose**: a transformer predicts a coarse camera pose in the scan frame, then three unrolled direct-alignment levels refine it. This experiment registers each left-camera RGB image of P0000 against its own LiDAR scan.
The principal contribution evaluated by the ablation is the **iterative alignment refinement** on top of the transformer prediction.

## 2. Protocol (reproducible)
- Data: TartanGround P0000 (omnidirectional wheeled robot, environment HQWesternSaloon, 589 frames at 10 Hz); every 2nd frame, n = 295 image/scan pairs. Images 640x640 pinhole (fx = fy = 320); the model resizes internally (518x518) and rescales intrinsics.
- Paper protocol (as in the repo's KITTI evaluation): the scan is moved by a random rigid transform (+-10 m in the ground plane, any yaw, seeded by frame index) and the model gets **no pose prior**.
- Success (the paper's recall): rotation error < 5 deg and camera-centre error < 2 m. Strict success: < 1 deg and < 5 cm.
- Model: released `fulkast/drs_vpt` weights, fp16 autocast, RTX 4090 Laptop (16 GB), GPU shared with other jobs (latency is an upper bound).
- Commands: `slam_eval/.venv_drsvpt/bin/python 04_drs_vpt/run_drs_vpt_tg.py --stride 2` then `python3 drs_analysis.py && python3 make_report.py && python3 videos_drs_vpt.py`.

## 3. Ground truth: provenance
| Quantity | Status | How obtained |
|---|---|---|
| Camera-LiDAR extrinsic `T_cam_lidar = [R_CAM_LIDAR | 0]` | **derived from provided data**, validated | dataset conventions measured in `00_data_audit`; LiDAR reprojected onto the PROVIDED rendered depth: median |dz| < 10 cm, and 88% of projected points within 10 cm (median over frames) |
| Rendered depth, images, LiDAR scans | **provided** by TartanGround | `depth_lcam_front`, `image_lcam_front`, `lidar` |
| Segmentation ids (used only to describe scenes) | **provided** | `seg_lcam_front` |
| Predictions (poses, confidences) | **estimated** by DRS-VPT | never used as ground truth |
The image-space check (Fig. 6) projects each scan with a pose and compares the projected depth with the provided rendered depth. It does not use the GT extrinsic, so it validates both the ground truth and the estimates independently.

## 4. Results (paper protocol, n = 295)
| metric | transformer only | full DRS-VPT |
|---|---|---|
| camera-centre error median / mean (m) | 0.639 / 1.31 | 0.179 / 1.17 |
| rotation error median / mean (deg) | 4.97 / 12.0 | 0.75 / 9.2 |
| recall (<5 deg and <2 m) | 48.1 % | 69.5 % |
| strict recall (<1 deg and <5 cm) | 0.0 % | 38.3 % |
| depth-consistency inliers (<10 cm), median | 0.03 | 0.43 (GT extrinsic: 0.88) |
| latency per frame | | map encode 129 ms + localise 271 ms |
Reference points: the paper reports 99.71% recall on KITTI; an earlier run of this same code on two KITTI raw drives (`slam_eval`) gave 100% recall with 0.3 deg / 3-7 cm median errors.

### Failure-mode breakdown (definition in `drs_analysis.py`)
- success (<0.5 m, <5 deg): 176 frames (59.7 %)
- rotation failure (5-90 deg): 65 frames (22.0 %)
- degraded (0.5-2 m): 29 frames (9.8 %)
- translation failure (>=2 m): 16 frames (5.4 %)
- rotation flip (>=90 deg): 9 frames (3.1 %)

### What predicts failure (Spearman rho against the final camera-centre error; Fig. 4)
- median LiDAR depth in FOV (m): rho = +0.15 (RTE), -0.05 (RRE)
- image coverage by LiDAR points: rho = -0.31 (RTE), -0.24 (RRE)
- LiDAR points in FOV: rho = -0.28 (RTE), -0.24 (RRE)
- sky fraction of the image: rho = +0.18 (RTE), -0.04 (RRE)
- ground fraction (segmentation): rho = +0.29 (RTE), +0.05 (RRE)
- mean per-point confidence: rho = -0.64 (RTE), -0.67 (RRE)

### Two failure regimes (Fig. 4; definitions in `make_report.py`)
- open field (sky > 40 % and ground > 40 % of the image): n = 77, recall 48 %, median error 1.63 m / 2.4 deg
- close wall (median LiDAR depth < 2 m, no sky or ground visible): n = 24, recall 12 %, median error 0.63 m / 16.0 deg
- all other scenes: n = 194, recall 85 %, median error 0.04 m / 0.5 deg

## 5. Reading
- Refinement is the main contribution and it helps: median translation error 0.64 m to 0.18 m and rotation 5.0 to 0.75 deg (Fig. 1-3).
- Zero-shot registration on these rendered images is **much less reliable than on KITTI**: recall 69% against 99.7% (paper) / 100% (own KITTI run). Rotation failures are the dominant failure mode; rotation flips of >= 90 deg occur in 9 frames.
- The model's mean per-point confidence is **strongly informative** about the error here (Fig. 7: Spearman rho = -0.64 for translation, -0.67 for rotation). In the earlier KITTI run of the same code the same summary carried essentially no signal (rho about -0.01, `slam_eval/`): on this harder data the confidence becomes a usable failure indicator. Whether that holds beyond one trajectory is untested.

## 6. Assumptions and limitations
- One trajectory in one environment (HQWesternSaloon), 295 frames: failure-mode shares are indicative, not generalisable; no between-environment claim.
- Cause of the domain gap is **not isolated**: rendered images, the sparse 16-ring (±15°) synthetic LiDAR (rings, no intensity), close-range scenes, and the scan being unclipped by the paper's pre-processing are all candidates (hypotheses, untested).
- GT extrinsic is derived (not a calibration file); its own error is bounded by the image-space check (88% within 10 cm).
- Latency measured while the GPU was shared: upper bound.
- `results.rrd` (Rerun) was not produced: the Rerun SDK is not installed here and was not downloaded.
