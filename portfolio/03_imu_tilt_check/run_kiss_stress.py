"""Pre-registered stress: KISS-ICP (kitti variant settings, same as slam_eval/run_kiss.py) with random point dropout.
usage: slam_eval/.venv_kiss/bin/python run_kiss_stress.py <drive_dir> <out_dir>   -> kiss_keep{10,3}.npy
"""
import sys, glob
from pathlib import Path
import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind

drive, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(glob.glob(str(drive / "velodyne_points/data/*.bin")))

for keep in (0.10, 0.03):
    rng = np.random.default_rng(0)
    cfg = KISSConfig(); cfg.data.max_range = 100.0; cfg.data.min_range = 5.0; cfg.data.deskew = True
    cfg.mapping.voxel_size = cfg.data.max_range / 100.0
    odom = KissICP(cfg); poses = []
    for f in files:
        pts = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        pts = np.asarray(kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(pts)))
        pts = pts[rng.random(len(pts)) < keep]
        ts = 0.5 * (-np.arctan2(pts[:, 1], pts[:, 0]) / np.pi + 1.0)
        odom.register_frame(pts, ts); poses.append(odom.last_pose.copy())
    np.save(out / f"kiss_keep{round(keep * 100)}.npy", np.array(poses)); print("keep", keep, len(poses))
