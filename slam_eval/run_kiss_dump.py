"""KISS-ICP internals dump for the advanced visualisation (separate from run_kiss.py / run_kiss_variants.py).
Run with the isolated venv:  .venv_kiss/bin/python run_kiss_dump.py <drive_dir> <out_dir>
env ADV_KISS_TS = empty (default; what kiss_icp's KITTI loader passes) | azimuth (== run_kiss_variants 'kitti': per-point timestamps from azimuth)
env ADV_NMAP / ADV_NRAW = per-frame point samples kept for local map / deskewed scan (smaller for long drives)
KITTI scan correction is always applied. Missing scans (frame-id gaps) extrapolate the constant-velocity prior over the gap, like run_kiss_variants.py.
"""
import os, sys, glob, time
from pathlib import Path
import numpy as np
from scipy.linalg import fractional_matrix_power
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind

drive, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ts_mode = os.environ.get("ADV_KISS_TS", "empty"); NMAP = int(os.environ.get("ADV_NMAP", 60000)); NRAW = int(os.environ.get("ADV_NRAW", 40000))
files = sorted(glob.glob(str(drive / "velodyne_points/data/*.bin"))); ids = np.array([int(Path(f).stem) for f in files])
cfg = KISSConfig(); cfg.data.max_range = 100.0; cfg.data.min_range = 5.0; cfg.data.deskew = True
cfg.mapping.voxel_size = cfg.data.max_range / 100.0  # what kiss_icp.config.parser does when voxel_size is unset
correct = lambda p: np.asarray(kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(p)))

odom = KissICP(cfg); rng = np.random.default_rng(0)
poses, sigma, times, nsrc, maps, srcs, raws = [], [], [], [], [], [], []
for k, f in enumerate(files):
    pts = correct(np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64))
    ts = 0.5 * (-np.arctan2(pts[:, 1], pts[:, 0]) / np.pi + 1.0) if ts_mode == "azimuth" else np.array([])
    gap = int(ids[k] - ids[k - 1]) if k > 0 else 1
    if gap > 1: odom.last_delta = np.real(np.linalg.matrix_power(odom.last_delta, gap))      # predict motion over `gap` frames
    sig = odom.adaptive_threshold.get_threshold()
    t0 = time.perf_counter(); frame, source = odom.register_frame(pts, ts); times.append(time.perf_counter() - t0)
    if gap > 1: odom.last_delta = np.real(fractional_matrix_power(odom.last_delta, 1.0 / gap))  # back to a per-frame velocity
    poses.append(odom.last_pose.copy()); sigma.append(sig); nsrc.append(len(source))
    R, t = odom.last_pose[:3, :3], odom.last_pose[:3, 3]; lm = odom.local_map.point_cloud()
    maps.append(lm[rng.permutation(len(lm))[:NMAP]].astype(np.float32))
    srcs.append((source @ R.T + t).astype(np.float32))                                          # registration points, world frame
    raws.append((frame[rng.permutation(len(frame))[:NRAW]] @ R.T + t).astype(np.float32))        # deskewed scan, world frame
np.save(out / "kiss_icp.npy", np.array(poses))
np.savez_compressed(out / "kiss_internals.npz", sigma=sigma, times=times, nsrc=nsrc,
                    **{f"map{i}": m for i, m in enumerate(maps)}, **{f"src{i}": s for i, s in enumerate(srcs)}, **{f"raw{i}": r for i, r in enumerate(raws)})
print(f"{len(poses)} scans, ts={ts_mode}, mean {1e3 * np.mean(times):.1f} ms/frame ({1 / np.mean(times):.1f} FPS), voxel {cfg.mapping.voxel_size} m, sigma {sigma[0]:.2f} -> {sigma[-1]:.3f} m")
