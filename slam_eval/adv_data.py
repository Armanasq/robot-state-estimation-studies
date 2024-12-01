"""Shared loader for the advanced visualisations. Everything is expressed in the frame-0 velodyne frame
(x forward, y left, z up). Reads (never writes) the outputs of run_slam.py / ORB-SLAM3 / KISS-ICP.
Drive selection: env ADV_DRIVE=0052 (default) | 0009.  Scans can be missing (0009: ids 177-180): everything scan-indexed is
re-indexed per FRAME (hold-last scan, interpolated translation for poses) so images, GT, ORB and LiDAR methods stay aligned by frame id.
"""
import os, sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DRV = os.environ.get("ADV_DRIVE", "0052")
_BASE = Path("/home/arman/project/slam_paper")
CALIB = _BASE / "data/2011_09_26_calib/2011_09_26"
CFG = {"0052": dict(drive=_BASE / "data/2011_09_26_drive_0052_sync/2011_09_26/2011_09_26_drive_0052_sync", out="out", adv="out_adv", kiss_ts="empty"),
       "0009": dict(drive=_BASE / "data2/2011_09_26/2011_09_26_drive_0009_sync", out="out2", adv="out_adv2", kiss_ts="azimuth")}[DRV]
DRIVE, OUT, ADV, KISS_TS = CFG["drive"], ROOT / CFG["out"], ROOT / CFG["adv"], CFG["kiss_ts"]
SEQ = OUT / "orb_seq"                      # KITTI-layout adapter + yaml made by run_slam.py / prep_orb_seq.py (read-only)
ADV.mkdir(exist_ok=True)
sys.argv = [sys.argv[0], str(DRIVE), str(CALIB), str(OUT)]  # run_slam parses argv at import time
sys.path.insert(0, str(ROOT))
from run_slam import metrics, T_cam0_velo, P0  # noqa: E402  (read-only use of run_slam.py)

Tvc = np.linalg.inv(T_cam0_velo)          # T_velo_cam0
NAMES = ["Ground truth (OXTS)", "ORB-SLAM3 stereo", "KISS-ICP", "Stereo VO (mine)", "LiDAR ICP s2submap (mine)"]
COLORS = {"Ground truth (OXTS)": "#ffffff", "ORB-SLAM3 stereo": "#ff9f1c", "KISS-ICP": "#2ec4b6",
          "Stereo VO (mine)": "#4ea8de", "LiDAR ICP s2submap (mine)": "#e5383b", "LiDAR ICP s2scan (mine)": "#b388eb"}
TITLE = f"KITTI raw 2011-09-26 drive {DRV}"

# ---- frame/scan bookkeeping
SCAN_IDS = np.array([int(p.stem) for p in sorted((DRIVE / "velodyne_points/data").glob("*.bin"))])
N = len(sorted((DRIVE / "image_00/data").glob("*.png")))
SCAN_OF_FRAME = np.clip(np.searchsorted(SCAN_IDS, np.arange(N), side="right") - 1, 0, None)
HAS_SCAN = np.isin(np.arange(N), SCAN_IDS)

def per_frame(x):
    """scan-indexed list/array -> frame-indexed (hold-last scan at frames without a scan)"""
    return [x[j] for j in SCAN_OF_FRAME] if isinstance(x, list) else np.asarray(x)[SCAN_OF_FRAME]

def expand_poses(P):
    """scan-indexed poses (S,4,4) -> frame-indexed (N,4,4); at missing frames: previous rotation, linearly interpolated translation"""
    out = np.empty((N, 4, 4))
    for f in range(N):
        j = SCAN_OF_FRAME[f]; out[f] = P[j]
        if not HAS_SCAN[f] and j + 1 < len(P):
            a = (f - SCAN_IDS[j]) / (SCAN_IDS[j + 1] - SCAN_IDS[j]); out[f, :3, 3] = (1 - a) * P[j][:3, 3] + a * P[j + 1][:3, 3]
    return out

def to_velo(P_cam):  # camera-0 frame poses -> velodyne frame poses
    return np.array([Tvc @ p @ np.linalg.inv(Tvc) for p in P_cam])

def load_kitti_poses(f):  # 12 numbers/row, row-major 3x4 T_w_cam0
    a = np.loadtxt(f).reshape(-1, 3, 4); P = np.tile(np.eye(4), (len(a), 1, 1)); P[:, :3] = a; return P

def quat_pose(row):  # TUM: t x y z qx qy qz qw
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4); T[:3, :3] = R.from_quat(row[4:8]).as_matrix(); T[:3, 3] = row[1:4]; return T

def load_orb_frames(path):
    """per-frame dump from adv/orb_dump.cc -> list of dicts"""
    frames, cur = [], None
    for line in open(path):
        if line[0] == "F":
            t = line.split(); cur = dict(i=int(t[1]), state=int(t[2]), t=float(t[3]), nkp=int(t[4]),
                                         Tcw=np.vstack([np.array(t[5:17], float).reshape(3, 4), [0, 0, 0, 1]]), kp=[]); frames.append(cur)
        else:
            t = line.split(); cur["kp"].append([float(t[1]), float(t[2]), float(t[3]), float(t[4])] + ([float(x) for x in t[5:10]] if t[4] == "1" else [np.nan] * 5))
    for f in frames: f["kp"] = np.array(f["kp"]).reshape(-1, 9)  # u v octave hasMP x y z id nObs
    return frames

def load():
    d = {"drive": DRV, "title": TITLE}
    d["gt_vel"], d["gt_cam"] = np.load(OUT / "gt_vel.npy"), np.load(OUT / "gt_cam.npy"); n = len(d["gt_vel"])
    d["t"] = np.loadtxt(SEQ / "times.txt")
    d["orb_cam"] = load_kitti_poses(ADV / "CameraTrajectory.txt")
    traj = {"Ground truth (OXTS)": d["gt_vel"], "ORB-SLAM3 stereo": to_velo(d["orb_cam"]), "KISS-ICP": expand_poses(np.load(ADV / "kiss_icp.npy")),
            "Stereo VO (mine)": to_velo(np.load(OUT / "stereo_vo.npy")), "LiDAR ICP s2submap (mine)": expand_poses(np.load(OUT / "lidar_scan2submap.npy"))}
    d["traj"] = {k: v[:n] for k, v in traj.items()}
    d["orb"] = load_orb_frames(ADV / "orb_frames.txt")
    kf = np.loadtxt(ADV / "KeyFrameTrajectory.txt").reshape(-1, 8)  # camera-0 world frame, Twc
    d["kf_t"] = kf[:, 0]; d["kf_cam"] = np.array([quat_pose(r) for r in kf]); d["kf_vel"] = to_velo(d["kf_cam"])
    k = np.load(ADV / "kiss_internals.npz"); ns = len(SCAN_IDS)
    d["kiss"] = dict(sigma=per_frame(k["sigma"]), times=per_frame(k["times"]), nsrc=per_frame(k["nsrc"]), maps=per_frame([k[f"map{i}"] for i in range(ns)]),
                     src=per_frame([k[f"src{i}"] for i in range(ns)]), raw=per_frame([k[f"raw{i}"] for i in range(ns)]))
    d["orb_times"] = np.loadtxt(ADV / "orb_times.txt")
    import re; ev = [l.strip() for l in open(ADV / "orb_dump.log") if re.search(r"loop|merge|lost|reset", l, re.I) and "Creation of new map" not in l]
    d["orb_events"] = ev; d["orb_events_txt"] = f"ORB-SLAM3 log: {len(ev)} loop/merge/lost/reset events" if ev else "ORB-SLAM3 log: no loop, merge, lost-tracking or reset events"
    # per-method ms/frame measured by run_slam.py (read-only) for the two hand-written baselines
    ms = {}
    try:
        for r in json.load(open(OUT / "comparison.json")): ms[r["name"]] = r["ms_per_frame"]
    except Exception: pass
    d["ms"] = {"vo": ms.get("stereo_VO (LK+PnP, frame-to-frame)", np.nan), "icp_s2m": ms.get("lidar_ICP_pt2plane (scan2submap)", np.nan), "icp_s2s": ms.get("lidar_ICP_pt2plane (scan2scan)", np.nan)}
    g = d["gt_vel"][:, :3, 3]; d["path"] = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
    d["oxts_acc"] = float(np.mean([np.loadtxt(f)[23] for f in sorted((DRIVE / "oxts/data").glob("*.txt"))]))
    # derived series
    d["err"] = {k: np.linalg.norm(v[:, :3, 3] - g, axis=1) for k, v in d["traj"].items() if k != NAMES[0]}
    yaw = lambda P: np.unwrap(np.arctan2(P[:, 1, 0], P[:, 0, 0]))
    gy = yaw(d["gt_vel"]); d["yaw_err"] = {k: np.degrees(yaw(v) - gy) for k, v in d["traj"].items() if k != NAMES[0]}
    dt = np.diff(d["t"][:n]); d["speed"] = {k: np.linalg.norm(np.diff(v[:, :3, 3], axis=0), axis=1) / dt for k, v in d["traj"].items()}
    d["metrics"] = {k: metrics(v, d["gt_vel"], k) for k, v in d["traj"].items() if k != NAMES[0]}
    return d

def depth_colors(z, lo=3, hi=45):
    import matplotlib; return (np.array(matplotlib.colormaps["turbo"](np.clip((z - lo) / (hi - lo), 0, 1)))[:, :3] * 255).astype(np.uint8)
