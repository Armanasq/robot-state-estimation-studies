# TartanGround P0000: measured conventions (none of these are stated in the paper or on the project page: S = stated by a source, V = verified by own measurement)

| Item | Value | Evidence (V) | Pinned by test |
|---|---|---|---|
| Frames / rate | 589 frames, 10 Hz, 58.8 s; IMU 100 Hz, 5880 samples (0..58.79 s) | file counts, `cam_time.npy`, `imu_time.npy`; last camera frame has no IMU sample at its instant | `test_dataset_contract` |
| Pose file | `x y z qx qy qz qw` per frame = T_world_body, quaternion xyzw, body-to-world | brute force over 2 quaternion orders x 2 directions x 24 axis maps vs KISS-ICP motion: best 19.8 deg median step-direction residual (next 51.7); rotation error vs GT 2.6 deg median | `test_pose_frame_convention_via_kiss_icp_rotation` |
| Body axes | NED-style: x forward, y right, z down; roll = pitch = 0 for all frames | pose quaternions qx = qy = 0; gyro x,y = 0 | `test_orientation_is_yaw_only` |
| LiDAR frame | x right, y forward, z up = `C0 @ body`, `C0 = [[0,1,0],[1,0,0],[0,0,-1]]`; co-located with the camera | depth<->LiDAR nearest-neighbour median 6 mm (frame 100); 25 mm median, 48 mm max over 21 frames | `test_depth_and_lidar_agree...` (+ negative control) |
| Camera | 640x640 pinhole, fx = fy = 320, cx = cy = 319.5 (90 deg FOV), optical axes x right, y down, z forward | same depth/LiDAR test (fx = 300 breaks it) | mutation-checked |
| Camera <- body | `R_CB = [[0,1,0],[0,0,1],[1,0,0]]` | derived from the two rows above | `test_exported_T_cam_imu_maps...` |
| Stereo | rcam = lcam + 0.250 m along body y (to the right) | median 0.250 m, max deviation < 2 mm | `test_stereo_baseline...` |
| Depth | PNG with 4 uint8 channels = one float32 planar depth in metres per pixel (`view('<f4')`); ~24% of pixels are sky/far (150..16,300 m) | decode + histogram | `test_depth_decodes...`, `test_far_depth_is_sky...` |
| LiDAR PLY | binary little-endian, x y z float32 only (no intensity, ring, time), 41k..47k points, range 2..100 m (clipped at 100); **16 rings** at -15..+15 deg elevation, ~2 deg apart (measured; the project page says "32 beam", this download does not show 32) | header + statistics + elevation histogram | `test_lidar_is_plain_xyz...`, `test_lidar_has_16_rings` |
| Segmentation | uint8 ids (35 distinct over sampled frames), **no id->name map in the download** | `seg_label_map.json` is shipped per environment upstream (project page) but absent here | `test_segmentation_label_map_present` (xfail) |
| IMU | derived from ground truth: pos/ori/vel equal GT to 1e-6; gyro integrates to GT rotation to 0.08 deg / 10 s (noise-free); `acc` = body-frame specific force = `acc_nograv_body + (0,0,-9.8)` exactly; accelerometer 99th pct 36 m/s^2 (configured max 2) + start-up transient | numbers in `test_imu.py` | `test_imu` |
| Motion | omnidirectional wheeled (prefix P0000 = omni on the project page); mean body velocity (fwd 1.34, lateral 0.84, vertical 0.20 m/s) | `vel_body` | - |
| Reference ground truth | official global point cloud / `sem_occ` **not in the download**; depth-derived proxy GT (front-FOV only) in `data/proxy_gt/` | coverage: 0.86-1.00 in front, 0.24-0.39 behind (early) | `test_proxy_ground_truth` |
