"""Run GenZ-ICP / GenZ-LIO / RKO-LIO (pip packages, isolated .venv_lio) on a KITTI raw drive.
usage: .venv_lio/bin/python adv_lio_run.py <drive_dir> <calib_dir> <out_dir> <genz_icp|genz_lio|rko_lio>
Writes <out_dir>/<method>.npy = scan-indexed LiDAR poses in the frame-0 velodyne frame (inv(P0) @ Pk), <method>_ids.npy (scan ids that
produced a pose) and <method>_ms.npy. IMU = KITTI OXTS (10 Hz, one sample per scan; ax..az specific force incl. gravity, wx..wz rad/s).
Same KITTI vertical scan correction for all three; per-point times reconstructed from azimuth (KITTI has none).
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")

drive, calib, out, method = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out.mkdir(parents=True, exist_ok=True)
vdir = drive / "velodyne_points"
ns = lambda f: np.array([np.datetime64(l.strip().replace(" ", "T"), "ns").astype(np.int64) for l in open(f)])
t_start, t_end = ns(vdir / "timestamps_start.txt"), ns(vdir / "timestamps_end.txt")
files = sorted((vdir / "data").glob("*.bin")); ids = np.array([int(f.stem) for f in files]); n = len(files)
oxts_t = ns(drive / "oxts/timestamps.txt"); ox = np.array([np.loadtxt(drive / f"oxts/data/{i:010d}.txt") for i in range(len(oxts_t))])
acc, gyr = ox[:, 11:14], ox[:, 17:20]
rows = {k: v for k, v in (l.split(":") for l in open(calib / "calib_imu_to_velo.txt") if ":" in l and l.split(":")[0] in "RT")}
T_velo_imu = np.eye(4); T_velo_imu[:3, :3] = np.array(rows["R"].split(), float).reshape(3, 3); T_velo_imu[:3, 3] = np.array(rows["T"].split(), float)
u, _, vt = np.linalg.svd(T_velo_imu[:3, :3]); T_velo_imu[:3, :3] = u @ vt   # KITTI R is orthonormal only to ~1e-7; RKO-LIO aborts (C++ terminate) unless exact
T_imu_velo = np.linalg.inv(T_velo_imu)   # LiDAR pose expressed in the IMU frame

from genz_icp.pybind import genz_icp_pybind as gp
def scan(f):
    p = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    return np.asarray(gp._correct_kitti_scan(gp._Vector3dVector(p)))
az_frac = lambda p: 0.5 * (-np.arctan2(p[:, 1], p[:, 0]) / np.pi + 1.0)   # fraction of the revolution, as kiss_icp's KITTI loader does

poses, ok_ids, ms = [], [], []
REC = []; rng = np.random.default_rng(0)   # per-scan internals for the videos (method's own world frame, made relative at the end)
def cap(x, m, c=None, r=60.0):
    x = np.asarray(x, np.float32).reshape(-1, 3)
    if c is not None and len(x): x = x[np.linalg.norm(x[:, :2] - c[:2], axis=1) < r]
    return x if len(x) <= m else x[rng.permutation(len(x))[:m]]
world = lambda x, P: np.asarray(x, float).reshape(-1, 3) @ P[:3, :3].T + P[:3, 3]
if method == "genz_icp":
    from genz_icp.genz_icp import GenZICP
    from genz_icp.config import GenZConfig
    odo = GenZICP(GenZConfig())                       # packaged defaults (deskew off); KITTI correction applied above
    for k, f in enumerate(files):
        p = scan(f); t0 = time.perf_counter(); npl, pl = odo.register_frame(p, np.array([])); ms.append(1e3 * (time.perf_counter() - t0))
        Q = odo.last_pose.copy(); poses.append(Q); ok_ids.append(ids[k]); c = Q[:3, 3]
        REC.append(dict(map=cap(odo.local_map.point_cloud(), 30000, c), a=cap(world(pl, Q), 6000), b=cap(world(npl, Q), 6000), scan=cap(world(p, Q), 15000), sc=dict(n_planar=len(pl), n_nonplanar=len(npl))))
elif method == "genz_lio":
    import genz_lio, pathlib
    from genz_lio import GenZLIO, load_config
    cfg = load_config(pathlib.Path(genz_lio.__file__).parent / "configs/default/velodyne.yaml")
    cfg.preprocess.scan_line = 64; cfg.preprocess.blind_min = 5.0
    cfg.mapping.extrinsic_r = T_imu_velo[:3, :3]; cfg.mapping.extrinsic_t = T_imu_velo[:3, 3]
    lio = GenZLIO(cfg); cur = 0; skipped = 0
    for k, f in enumerate(files):
        b, e = t_start[k] * 1e-9, t_end[k] * 1e-9
        stop = np.searchsorted(oxts_t * 1e-9, e, side="right"); sel = range(cur, stop); cur = stop
        imu = np.array([[oxts_t[j] * 1e-9, *acc[j], *gyr[j]] for j in sel]).reshape(-1, 7)
        if len(imu) == 0: skipped += 1; continue
        t0 = time.perf_counter(); r = lio.register_scan(scan(f), b, e, imu); ms.append(1e3 * (time.perf_counter() - t0))
        if not r.valid: skipped += 1; continue
        Q = np.asarray(lio.lidar_pose).copy(); poses.append(Q); ok_ids.append(ids[k]); sn = lio.visualization_snapshot; c = Q[:3, 3]
        REC.append(dict(map=cap(sn["map"], 30000, c), a=cap(sn["planar"], 6000), b=cap(sn["non_planar"], 6000), scan=cap(world(r.deskewed, Q), 15000),
                        sc={a: float(getattr(r, a)) for a in ("plane_matches", "point_matches", "leaf_size", "setpoint", "voxelized_points", "scale_indicator")}))
    print("skipped scans:", skipped)
elif method == "rko_lio":
    from rko_lio.config import LIOConfig
    from rko_lio.lio import LIO
    lio = LIO(LIOConfig(deskew=True, max_range=100.0, min_range=5.0, max_num_threads=1))
    cur = 0; dropped = 0
    for k, f in enumerate(files):
        b, e = int(t_start[k]), int(t_end[k])
        stop = np.searchsorted(oxts_t, e, side="right")
        for j in range(cur, stop): lio.add_imu_measurement(acc[j], gyr[j], int(oxts_t[j]), T_velo_imu)   # base frame = LiDAR frame
        cur = stop
        p = scan(f); tt = (b + az_frac(p) * (e - b)).astype(np.int64)
        try: am = float(lio.interval_stats().imu_accel_mag_mean)
        except Exception: am = np.nan
        t0 = time.perf_counter()
        try: ds = lio.register_scan(p, tt, np.eye(4), b, e)
        except Exception as ex: dropped += 1; print("drop", ids[k], str(ex)[:90]); continue
        ms.append(1e3 * (time.perf_counter() - t0)); Q = lio.pose().copy(); poses.append(Q); ok_ids.append(ids[k]); mp = lio.map_point_cloud()
        REC.append(dict(map=cap(mp, 30000, Q[:3, 3]), a=np.zeros((0, 3), np.float32), b=np.zeros((0, 3), np.float32), scan=cap(world(ds, Q), 15000), sc=dict(map_n=len(mp), imu_accel_mag=am, scan_pts=len(ds))))
    print("dropped scans:", dropped)
else: raise SystemExit("method?")

P = np.array(poses); P0inv = np.linalg.inv(P[0]); P = np.einsum("ij,njk->nik", P0inv, P)
rel = lambda x: (x.astype(float) @ P0inv[:3, :3].T + P0inv[:3, 3]).astype(np.float32)
kv = {f"{nm}{i}": rel(r[nm]) for i, r in enumerate(REC) for nm in ("map", "a", "b", "scan")}
for nm in REC[0]["sc"]: kv["sc_" + nm] = np.array([r["sc"][nm] for r in REC])
np.savez_compressed(out / f"{method}_internals.npz", **kv)   # relative to first LiDAR pose
np.save(out / f"{method}.npy", P); np.save(out / f"{method}_ids.npy", np.array(ok_ids)); np.save(out / f"{method}_ms.npy", np.array(ms))
print(f"{method}: {len(P)}/{n} poses, mean {np.mean(ms):.1f} ms/scan, path {np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum():.2f} m, end {np.round(P[-1, :3, 3], 2)}")
