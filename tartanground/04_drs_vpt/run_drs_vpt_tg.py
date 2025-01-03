"""DRS-VPT (ori-drs/drs-vpt) zero-shot image<->LiDAR registration on TartanGround P0000: lcam_front RGB vs its own LiDAR scan.
Run: slam_eval/.venv_drsvpt/bin/python run_drs_vpt_tg.py [--stride 2]     (GPU: wrap with flock /tmp/tg_gpu.lock)
GT = exact simulator extrinsic: x_cam = R_CAM_LIDAR x_lidar (pure rotation, same origin; measured in 00_data_audit).
Modes: calib = scan unperturbed; paper = the paper protocol (scan moved by a random rigid transform, +-10 m in the ground plane, any yaw, no prior).
Saves runs/drs_vpt/{metrics.json, internals.pkl} (internals: per frame the 4 stage poses transformer-only / align level 0,1,2, resampled cloud, confidences)."""
import sys, json, time, pickle, argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T
from drs_vpt.hub import load_model
from drs_vpt.inference import encode_map, localize, read_image, resize_to_model, _pose

ap = argparse.ArgumentParser(); ap.add_argument("--stride", type=int, default=2); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
out = ROOT / "runs/drs_vpt"; out.mkdir(parents=True, exist_ok=True)
seq = T.TartanGroundSeq(); K = T.K.copy()
T_c_v = np.eye(4); T_c_v[:3, :3] = T.R_CAM_LIDAR                     # x_cam = T_c_v @ x_lidar

def err(Tm, Tg):  # rotation (deg), camera-centre error (m): same formulas as drs_vpt.viz.pose_error
    R, t, Rg, tg = Tm[:3, :3], Tm[:3, 3], Tg[:3, :3], Tg[:3, 3]
    return float(np.rad2deg(Rotation.from_matrix(R @ Rg.T).magnitude())), float(np.linalg.norm(-(R.T @ t) + Rg.T @ tg))

def perturb(idx):
    r = np.random.default_rng(idx); Tp = np.eye(4)
    Tp[:3, :3] = Rotation.from_euler("z", r.uniform(-np.pi, np.pi)).as_matrix(); Tp[:2, 3] = r.uniform(-10, 10, 2); return Tp     # LiDAR frame: z up, so a yaw about z + shift in x,y

ids = seq.frame_ids[::a.stride]; ids = ids[:a.limit] if a.limit else ids
model = load_model(device="cuda"); rows, internals = [], []
for n, k in enumerate(ids):
    img = read_image(seq.root / f"image_lcam_front/image_lcam_front/{k:06d}_lcam_front.png"); pts = seq.lidar(k).astype(np.float64)
    for mode in ("calib", "paper"):
        Tp = np.eye(4) if mode == "calib" else perturb(k)
        cl = pts @ Tp[:3, :3].T + Tp[:3, 3]; cen = cl.mean(0); cl = cl - cen
        Ts = np.eye(4); Ts[:3, 3] = -cen; Tg = T_c_v @ np.linalg.inv(Ts @ Tp)                  # input-cloud frame -> camera
        t0 = time.perf_counter(); enc = encode_map(model, cl.astype(np.float32), 0.02); t1 = time.perf_counter()
        o = localize(model, img, enc, K); t2 = time.perf_counter(); c = o["raw"]["cloud"]
        stages = [o["T_w2c_coarse"]] + [_pose(c["cloud_quats_opt"][0][l], c["cloud_trans_opt"][0][l]) for l in range(3)]
        e = [err(s, Tg) for s in stages]
        rows.append(dict(idx=k, mode=mode, rre=e[-1][0], rte=e[-1][1], rre_coarse=e[0][0], rte_coarse=e[0][1], stage_err=e, n_pts=len(pts), t_encode=t1 - t0, t_localize=t2 - t1))
        if mode == "paper":
            internals.append(dict(idx=k, Tp=Tp, cen=cen, Tg=Tg, stages=[np.asarray(s) for s in stages], K=np.asarray(o["K"]), img=resize_to_model(img)[0],
                                  X=c["resampled_cloud_coords"][0].float().cpu().numpy(), conf=c["cloud_conf"].reshape(-1).float().cpu().numpy(), err=e))
    if n % 10 == 0: print(f"[{n + 1}/{len(ids)}] frame {k}: " + " | ".join(f"{r['mode']}: {r['rre']:.2f} deg {r['rte']:.3f} m" for r in rows[-2:]), flush=True)

def summ(rs):
    f = lambda key: np.array([r[key] for r in rs]); ok = (f("rre") < 5) & (f("rte") < 2)
    return dict(n=len(rs), recall_pct=100 * float(ok.mean()), rre_mean=float(f("rre").mean()), rre_median=float(np.median(f("rre"))), rte_mean=float(f("rte").mean()), rte_median=float(np.median(f("rte"))),
                rte_p95=float(np.percentile(f("rte"), 95)), rte_max=float(f("rte").max()), rre_max=float(f("rre").max()), coarse_rte_median=float(np.median(f("rte_coarse"))), coarse_rre_median=float(np.median(f("rre_coarse"))),
                recall_5cm_1deg_pct=100 * float(((f("rre") < 1) & (f("rte") < 0.05)).mean()), ms_encode=1e3 * float(f("t_encode").mean()), ms_localize=1e3 * float(f("t_localize").mean()))
summary = {m: summ([r for r in rows if r["mode"] == m]) for m in ("calib", "paper")}
json.dump(dict(stride=a.stride, summary=summary, rows=rows), open(out / "metrics.json", "w"), indent=1); pickle.dump(internals, open(out / "internals.pkl", "wb"))
print(json.dumps(summary, indent=1))
