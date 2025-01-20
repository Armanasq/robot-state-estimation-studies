"""KISS-ICP (pip kiss-icp 1.3.0, isolated venv) on TartanGround LiDAR. PLYs are x/y/z only -> no deskew.
Run: slam_eval/.venv_kiss/bin/python run_kiss_icp.py <out_dir> [max_range_m ...]   (writes kiss_r<max_range>.npy: (N,4,4) poses in the LiDAR frame of scan 0)"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import tg_data as T
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ranges = [float(x) for x in sys.argv[2:]] or [100.0]
seq = T.TartanGroundSeq()
for mr in ranges:
    cfg = KISSConfig(); cfg.data.max_range = mr; cfg.data.min_range = 1.0; cfg.data.deskew = False; cfg.mapping.voxel_size = mr / 100.0
    odom = KissICP(cfg); poses, ms = [], []
    for k in seq.frame_ids:
        pts = seq.lidar(k).astype(np.float64); t0 = time.perf_counter(); odom.register_frame(pts, np.array([])); ms.append(time.perf_counter() - t0); poses.append(odom.last_pose.copy())
    np.save(out / f"kiss_r{int(mr)}.npy", np.array(poses)); print(f"max_range {mr:g} (voxel {mr / 100:g}): {len(poses)} scans, {1e3 * np.mean(ms):.1f} ms/scan")
