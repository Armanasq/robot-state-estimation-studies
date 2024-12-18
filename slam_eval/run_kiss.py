"""KISS-ICP (pip kiss-icp 1.3.0) on a KITTI raw drive. Run with .venv_kiss/bin/python.
usage: python run_kiss.py <drive_dir> <out_dir>
Variants: plain (no deskew, no KITTI scan correction) and kitti (azimuth-timestamp deskew + _correct_kitti_scan,
exactly what kiss_icp/datasets/kitti_raw.py does).
"""
import sys, glob, time
from pathlib import Path
import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind

drive, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(glob.glob(str(drive / "velodyne_points/data/*.bin")))

def run(deskew, correct):
    cfg = KISSConfig(); cfg.data.max_range = 100.0; cfg.data.min_range = 5.0; cfg.data.deskew = deskew
    cfg.mapping.voxel_size = cfg.data.max_range / 100.0  # same rule as config/parser.py
    odom = KissICP(cfg); poses, times = [], []
    for f in files:
        pts = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        if correct:
            pts = np.asarray(kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(pts)))
        ts = 0.5 * (-np.arctan2(pts[:, 1], pts[:, 0]) / np.pi + 1.0)  # same as KITTIRawDataset.get_timestamps
        t0 = time.perf_counter(); odom.register_frame(pts, ts); times.append(time.perf_counter() - t0)
        poses.append(odom.last_pose.copy())
    return np.array(poses), np.array(times)

for name, dk, co in (("plain", False, False), ("kitti", True, True)):
    p, t = run(dk, co)
    np.save(out / f"kiss_{name}.npy", p); np.save(out / f"kiss_{name}_times.npy", t)
    print(name, len(p), "frames, mean %.1f ms/frame (first frame %.1f ms)" % (1e3 * t[1:].mean(), 1e3 * t[0]))
