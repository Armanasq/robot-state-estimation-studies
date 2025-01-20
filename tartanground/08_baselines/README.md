# 08 Baselines (reference trajectories; every project's result should be read against these)
Run: `slam_eval/.venv_kiss/bin/python run_kiss_icp.py runs 100 30` · `python3 run_orbslam3.py` (uses `slam_eval/adv/build/orb_dump`, no GUI). Tests: `python3 -m pytest 08_baselines`.

| Method | Result on P0000 (111.5 m) | Reading |
|---|---|---|
| KISS-ICP, max_range 100 (voxel 1 m), no deskew (PLYs carry no per-point time) | rotation error 2.6 deg median; anchored ATE 4.19 m (3.8%), SE(3)-aligned 2.26 m, Sim(3) scale 1.127; path 143 m vs 111 m | tracks; translation jittery on 0.19 m steps |
| KISS-ICP, max_range 30 (voxel 0.3 m) | rotation error 45 deg median, anchored ATE 11 m | the "indoor" tuning fails: do not use |
| ORB-SLAM3 stereo (b = 0.25 m, 2000 ORB, ThDepth 60) | tracked 393/589 frames (66.7%), 191 lost, 5 re-initialisations, longest run 91 frames; good segments ATE 0.05-0.26 m, scale 0.94-1.01; two segments scale 0.54 and 0.80 | not a continuous pose source; hypothesis (my inference, untested): close scenes (median depth 2.4 m) + sideways motion + up to 1 rad/s yaw rate |
Pose sources for downstream tests: ground truth (with injected noise), KISS-ICP. ORB-SLAM3 only per-segment.
