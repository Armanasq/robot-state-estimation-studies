"""FoundationVIO analysis on TartanGround P0000: SE(3)-aligned trajectory metrics (scale NOT absorbed), orientation error, RPE, scale over time,
IMU excitation, reconstruction error against the OFFICIAL reference cloud. Runs: slam, odom, noimu_slam, noimu_odom, consumer_odom (runs/foundationvio/ablation/*).
Ground truth provenance: poses = PROVIDED (pose_lcam_front.txt, body NED); IMU frame = body; reference geometry = PROVIDED global RGB cloud (HQWesternSaloon), restricted to the
observable region (derived subset). Predictions are never used as ground truth.   python3 fvio_analysis.py -> deliverables/{metrics.csv, per_frame.csv}"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_metrics as M, tg_gt
RUNS = ROOT / "runs/foundationvio/ablation"; DEL = Path(__file__).resolve().parent / "deliverables"; DEL.mkdir(exist_ok=True)
NAMES = {"slam": "full (IMU + loop closure)", "odom": "full, odometry only (no loop closure)", "noimu_slam": "no IMU (loop closure)", "noimu_odom": "no IMU (odometry only)", "consumer_odom": "consumer-grade IMU noise (odometry)"}
seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); P_w = Twb[:, :3, 3]; R_w = Twb[:, :3, :3]

def load_run(name):
    f = glob.glob(str(RUNS / name / "results/*/*/tum_poses.csv"))
    if not f: return None
    a = np.loadtxt(sorted(f)[-1]); ts = a[:, 0]; k = np.rint(ts * T.IMG_HZ).astype(int); ok = (k >= 0) & (k < seq.n); return dict(ts=ts[ok], k=k[ok], p=a[ok, 1:4], R=Rot.from_quat(a[ok, 4:8]).as_matrix(), dir=Path(f[-1]).parent)

def metrics_for(r):
    pe, pg = r["p"], P_w[r["k"]]; s, R, t = M.umeyama(pe, pg); sc, _, _ = M.umeyama(pe, pg, True)             # SE(3): scale fixed to 1; Sim(3) only to read the scale
    pa = pe @ R.T + t; err = np.linalg.norm(pa - pg, axis=1); Ra = R @ r["R"]; rot = np.array([np.degrees(Rot.from_matrix(R_w[k].T @ Ra[i]).magnitude()) for i, k in enumerate(r["k"])])
    out = dict(ate_se3_rmse=float(np.sqrt((err ** 2).mean())), ate_se3_max=float(err.max()), rot_err_mean=float(rot.mean()), rot_err_max=float(rot.max()), scale_sim3=float(sc), scale_error_pct=float(100 * abs(sc - 1)),
               path_est=float(np.linalg.norm(np.diff(pe, axis=0), axis=1).sum()), path_gt=float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()), n_frames=len(pe), duration_s=float(r["ts"][-1] - r["ts"][0]))
    out["path_ratio"] = out["path_est"] / out["path_gt"]
    for d, nm in ((5, "1s"), (10, "2s")):                                                                       # RPE over d poses (poses are 5 Hz)
        te, re_ = [], []
        for i in range(len(pa) - d):
            dg = np.linalg.inv(np.r_[np.c_[R_w[r["k"][i]], pg[i]], [[0, 0, 0, 1]]]) @ np.r_[np.c_[R_w[r["k"][i + d]], pg[i + d]], [[0, 0, 0, 1]]]
            de = np.linalg.inv(np.r_[np.c_[Ra[i], pa[i]], [[0, 0, 0, 1]]]) @ np.r_[np.c_[Ra[i + d], pa[i + d]], [[0, 0, 0, 1]]]; E = np.linalg.inv(dg) @ de; te.append(np.linalg.norm(E[:3, 3])); re_.append(np.degrees(Rot.from_matrix(E[:3, :3]).magnitude()))
        out[f"rpe_trans_rmse_{nm}"] = float(np.sqrt(np.mean(np.square(te)))); out[f"rpe_rot_mean_{nm}"] = float(np.mean(re_))
    return out, dict(pa=pa, err=err, rot=rot, R=R, t=t)

def recon_metrics(r, al, ref_tree, stride=3):
    files = sorted(glob.glob(str(r["dir"] / "slam_clouds_downsampled/cloud_*.ply")))
    if not files: return {}
    import open3d as o3d; pts = []
    for f in files[::stride]: pts.append(np.asarray(o3d.io.read_point_cloud(f).points))
    X = np.concatenate(pts) @ al["R"].T + al["t"]; X = X[np.linalg.norm(X - X.mean(0), axis=1) < 60]; d = ref_tree.query(X[::5])[0]
    return dict(recon_median_m=float(np.median(d)), recon_mean_m=float(d.mean()), recon_prec_5cm=float((d < .05).mean()), recon_prec_10cm=float((d < .10).mean()), recon_n_pts=int(len(X)))

if __name__ == "__main__":
    ref = tg_gt.reference(12.0, "world"); tree = cKDTree(ref); rows, frames = [], []
    for name in NAMES:
        r = load_run(name)
        if r is None: print("missing run", name); continue
        m, al = metrics_for(r); m.update(recon_metrics(r, al, tree)); info = json.load(open(RUNS / name / "run_info.json")) if (RUNS / name / "run_info.json").exists() else {}
        m.update(run=name, description=NAMES[name], use_imu=info.get("use_imu"), loop_closure=info.get("loop_closure"), wall_s=info.get("total_wall_s"), gpu_peak_MB=info.get("gpu_peak_alloc_MB")); rows.append(m)
        for i in range(len(r["k"])): frames.append(dict(run=name, frame=int(r["k"][i]), t=float(r["ts"][i]), pos_err=float(al["err"][i]), rot_err=float(al["rot"][i])))
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k in ("ate_se3_rmse", "scale_sim3", "path_ratio", "rot_err_mean", "rpe_trans_rmse_1s", "recon_median_m")}, flush=True)
    pd.DataFrame(rows).to_csv(DEL / "metrics.csv", index=False); pd.DataFrame(frames).to_csv(DEL / "per_frame.csv", index=False)
