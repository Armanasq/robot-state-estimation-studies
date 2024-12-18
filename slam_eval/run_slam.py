"""Stereo VO + LiDAR odometry on a KITTI raw sequence, scored against OXTS ground truth.
usage: python3 -I run_slam.py <drive_dir> <calib_dir> <out_dir>
"""
import sys, time, glob, json, resource
from pathlib import Path
import numpy as np, cv2, open3d as o3d
from scipy.linalg import fractional_matrix_power

drive, calib, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)


# ---------- calibration + ground truth ----------
def kv(path, key):
    for l in open(path):
        if l.startswith(key + ":"):
            return np.array(l.split(":")[1].split(), float)

def T(R, t):
    M = np.eye(4); M[:3, :3] = np.reshape(R, (3, 3)); M[:3, 3] = t; return M

T_velo_imu = T(kv(calib / "calib_imu_to_velo.txt", "R"), kv(calib / "calib_imu_to_velo.txt", "T"))
R_rect = np.eye(4); R_rect[:3, :3] = kv(calib / "calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
T_cam0_velo = R_rect @ T(kv(calib / "calib_velo_to_cam.txt", "R"), kv(calib / "calib_velo_to_cam.txt", "T"))
T_cam0_imu = T_cam0_velo @ T_velo_imu
P0 = kv(calib / "calib_cam_to_cam.txt", "P_rect_00").reshape(3, 4)
P1 = kv(calib / "calib_cam_to_cam.txt", "P_rect_01").reshape(3, 4)
K = P0[:3, :3]; fx = K[0, 0]; baseline = (P0[0, 3] - P1[0, 3]) / fx


def load_gt():
    """OXTS -> T_world_imu per frame (KITTI devkit convention, Mercator)."""
    files = sorted(glob.glob(str(drive / "oxts/data/*.txt")))
    d = np.array([np.loadtxt(f) for f in files])
    er, s = 6378137.0, np.cos(d[0, 0] * np.pi / 180)
    poses = []
    for lat, lon, alt, rx, ry, rz in d[:, :6]:
        t = [s * er * lon * np.pi / 180, s * er * np.log(np.tan((90 + lat) * np.pi / 360)), alt]
        Rx = cv2.Rodrigues(np.array([rx, 0, 0]))[0]; Ry = cv2.Rodrigues(np.array([0, ry, 0]))[0]
        Rz = cv2.Rodrigues(np.array([0, 0, rz]))[0]
        poses.append(T(Rz @ Ry @ Rx, t))
    return np.array(poses)

def rel0(P):  # express every pose relative to frame 0
    return np.array([np.linalg.inv(P[0]) @ p for p in P])


# ---------- stereo visual odometry ----------
lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

def detect(img, n=1500, grid=(4, 8)):
    h, w = img.shape; pts = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            y0, y1, x0, x1 = i * h // grid[0], (i + 1) * h // grid[0], j * w // grid[1], (j + 1) * w // grid[1]
            c = cv2.goodFeaturesToTrack(img[y0:y1, x0:x1], n // (grid[0] * grid[1]), 0.01, 8)
            if c is not None: pts.append(c.reshape(-1, 2) + [x0, y0])
    return np.concatenate(pts).astype(np.float32)

def track(a, b, pa):
    pb, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pa, None, **lk)
    pr, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, pb, None, **lk)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pr - pa, axis=1) < 0.5)
    h, w = a.shape; ok &= (pb[:, 0] >= 0) & (pb[:, 0] < w) & (pb[:, 1] >= 0) & (pb[:, 1] < h)
    return pb, ok

def triangulate(L, R):
    p = detect(L); pr, ok = track(L, R, p)
    disp = p[:, 0] - pr[:, 0]; ok &= (np.abs(p[:, 1] - pr[:, 1]) < 1.0) & (disp > 1.0)
    p, disp = p[ok], disp[ok]; z = fx * baseline / disp; keep = z < 60
    p, z = p[keep], z[keep]
    X = np.stack([(p[:, 0] - K[0, 2]) * z / fx, (p[:, 1] - K[1, 2]) * z / fx, z], 1)
    return p, X

def stereo_vo():
    Ls = sorted(glob.glob(str(drive / "image_00/data/*.png"))); Rs = sorted(glob.glob(str(drive / "image_01/data/*.png")))
    n = len(Ls); poses = [np.eye(4)]; times = []; inl = []
    prev = None
    for i in range(n):
        L = cv2.imread(Ls[i], 0); R = cv2.imread(Rs[i], 0)
        t0 = time.perf_counter()
        if prev is not None:
            pl, Xl = prev[2], prev[3]
            pb, ok = track(prev[0], L, pl)
            obj, img = Xl[ok].astype(np.float64), pb[ok].astype(np.float64)
            okp, rv, tv, idx = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=300, reprojectionError=1.5,
                                                  confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            if okp and idx is not None and len(idx) >= 10:
                idx = idx[:, 0]
                rv, tv = cv2.solvePnPRefineLM(obj[idx], img[idx], K, None, rv, tv)
                inl.append(len(idx))
                Tk = T(cv2.Rodrigues(rv)[0], tv[:, 0])  # X_k = Tk X_{k-1}
            else:
                Tk = np.eye(4); inl.append(0)  # tracking lost: hold pose (counted in report)
            poses.append(poses[-1] @ np.linalg.inv(Tk))
        p, X = triangulate(L, R)
        prev = (L, R, p, X)
        times.append(time.perf_counter() - t0)
    return np.array(poses), np.array(times), inl


# ---------- LiDAR odometry ----------
def load_scan(f, voxel=0.5):
    pts = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    r = np.linalg.norm(pts, axis=1); pts = pts[(r > 3) & (r < 60)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30))
    return pc

def per_step(rel, gap):
    """Per-frame motion from a relative pose spanning `gap` frames (gap>1 happens when scans are missing)."""
    return rel if gap == 1 else np.real(fractional_matrix_power(rel, 1.0 / gap))

def lidar_odom(mode, window=10):
    fs = sorted(glob.glob(str(drive / "velodyne_points/data/*.bin")))
    P = lambda a, b: o3d.pipelines.registration.registration_icp(
        a, b, 1.0, init, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
    ids = [int(Path(f).stem) for f in fs]  # frame index from filename: raw drives can have missing scans (e.g. 0009: 177-180)
    poses = [np.eye(4)]; times = []; scans = []; vel = np.eye(4)
    for i, f in enumerate(fs):
        t0 = time.perf_counter(); sc = load_scan(f)
        if i > 0:
            if mode == "scan2scan":
                tgt = scans[-1][1]; tgt_pose = poses[-1]
            else:  # scan-to-submap: last `window` scans stacked in world frame
                tgt = o3d.geometry.PointCloud()
                for pose_j, pc_j in zip(poses[-window:], [s[1] for s in scans[-window:]]):
                    tgt += o3d.geometry.PointCloud(pc_j).transform(pose_j)
                tgt = tgt.voxel_down_sample(0.5); tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30))
                tgt_pose = np.eye(4)
            init = np.linalg.inv(tgt_pose) @ poses[-1] @ np.linalg.matrix_power(vel, ids[i] - ids[i - 1])  # constant-velocity guess, extrapolated across scan gaps
            res = P(sc, tgt)
            new = tgt_pose @ res.transformation
            vel = per_step(np.linalg.inv(poses[-1]) @ new, ids[i] - ids[i - 1])
            poses.append(new)
        scans.append((i, sc)); times.append(time.perf_counter() - t0)
    return np.array(poses), np.array(times)


# ---------- metrics ----------
def umeyama(src, dst):  # rigid, no scale
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ S @ Vt
    return R, mu_d - R @ mu_s

def rot_err(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

def metrics(est, gt, name):
    n = min(len(est), len(gt)); est, gt = est[:n], gt[:n]
    pe, pg = est[:, :3, 3], gt[:, :3, 3]
    e0 = np.linalg.norm(pe - pg, axis=1)  # frame-0 anchored, no alignment
    R, t = umeyama(pe, pg); ea = np.linalg.norm((pe @ R.T + t) - pg, axis=1)
    path = np.sum(np.linalg.norm(np.diff(pg, axis=0), axis=1))
    m = dict(name=name, frames=n, gt_path_m=path, ATE_rmse_anchored_m=float(np.sqrt((e0 ** 2).mean())),
             ATE_rmse_SE3aligned_m=float(np.sqrt((ea ** 2).mean())), final_drift_m=float(e0[-1]),
             final_drift_pct=float(100 * e0[-1] / path))
    for d in (1, 10):  # RPE over d frames
        te, re, dist = [], [], []
        for i in range(n - d):
            dg = np.linalg.inv(gt[i]) @ gt[i + d]; de = np.linalg.inv(est[i]) @ est[i + d]; E = np.linalg.inv(dg) @ de
            te.append(np.linalg.norm(E[:3, 3])); re.append(rot_err(E[:3, :3])); dist.append(np.linalg.norm(dg[:3, 3]))
        m[f"RPE{d}_trans_rmse_m"] = float(np.sqrt(np.mean(np.square(te))))
        m[f"RPE{d}_trans_pct"] = float(100 * np.sum(te) / np.sum(dist))
        m[f"RPE{d}_rot_deg_per_m"] = float(np.sum(re) / np.sum(dist))
    return m


if __name__ == "__main__":
    Tw_imu = load_gt()
    gt_cam = rel0(np.array([p @ np.linalg.inv(T_cam0_imu) for p in Tw_imu]))   # cam0 poses, frame-0 origin
    gt_vel = rel0(np.array([p @ np.linalg.inv(T_velo_imu) for p in Tw_imu]))  # velodyne poses, frame-0 origin
    results = []; rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ids = np.array([int(Path(f).stem) for f in sorted(glob.glob(str(drive / "velodyne_points/data/*.bin")))]); np.save(out / "lidar_ids.npy", ids)

    est, tm, inl = stereo_vo()
    m = metrics(est, gt_cam, "stereo_VO (LK+PnP, frame-to-frame)")
    m.update(ms_per_frame=float(1e3 * tm.mean()), fps=float(1 / tm.mean()), min_inliers=int(min(inl)), median_inliers=float(np.median(inl)),
             lost_frames=int(sum(i == 0 for i in inl))); results.append(m); np.save(out / "stereo_vo.npy", est)

    for mode in ("scan2scan", "scan2submap"):
        est, tm = lidar_odom(mode)
        m = metrics(est, gt_vel[ids], f"lidar_ICP_pt2plane ({mode})")
        m.update(ms_per_frame=float(1e3 * tm.mean()), fps=float(1 / tm.mean())); results.append(m); np.save(out / f"lidar_{mode}.npy", est)

    np.save(out / "gt_cam.npy", gt_cam); np.save(out / "gt_vel.npy", gt_vel)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump(dict(results=results, peak_rss_MB=peak), open(out / "results.json", "w"), indent=1)
    for m in results:
        print(json.dumps(m, indent=1))
    print("peak RSS MB", round(peak))
