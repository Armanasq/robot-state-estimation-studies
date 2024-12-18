"""Re-run DRS-VPT (ori-drs/drs-vpt, Fu & Fallon) on KITTI raw drives: image_02 vs its own raw Velodyne sweep.
Run with .venv_drsvpt/bin/python.   usage: run_drsvpt.py <drive_dir> <calib_dir> <out_json> [--stride N] [--limit N]
GT = factory camera-LiDAR calibration (same derivation as drs-vpt scripts/export_demo_sample.py::kitti_raw_frame).
Modes per frame: "calib"  = scan unperturbed (calibration estimate);
                 "paper"  = paper protocol: scan moved by random rigid transform, +-10 m in the ground plane, any yaw
                            (seeded by frame index), no pose prior given to the model.
Also: joint calibration over 6 frames (drs_vpt.inference.calibrate), 3 disjoint frame sets.
Metrics (as in drs_vpt.viz.pose_error): rotation error (deg), camera-centre error (m); recall = RRE<5 deg and RTE<2 m.
"""
import sys, json, glob, time, argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from drs_vpt.hub import load_model
from drs_vpt.inference import encode_map, localize, read_image, calibrate

ap = argparse.ArgumentParser(); ap.add_argument("drive"); ap.add_argument("calib"); ap.add_argument("out")
ap.add_argument("--stride", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); drive, calib = Path(a.drive), Path(a.calib)

def calib_file(p):
    d = {}
    for l in open(p):
        k, _, v = l.partition(":")
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d
c2c, v2c = calib_file(calib / "calib_cam_to_cam.txt"), calib_file(calib / "calib_velo_to_cam.txt")
P = c2c["P_rect_02"].reshape(3, 4); K = P[:, :3]
T_c0_v = np.eye(4); T_c0_v[:3, :3], T_c0_v[:3, 3] = v2c["R"].reshape(3, 3), v2c["T"]
Rr = np.eye(4); Rr[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
T_c2_c0 = np.eye(4); T_c2_c0[:3, 3] = np.linalg.solve(K, P[:, 3])
T_c_v = T_c2_c0 @ Rr @ T_c0_v  # x_cam2 = T_c_v @ x_velo

def err(T_w2c, T_gt_w2c):  # rotation (deg) and camera-centre (m) error, same formulas as drs_vpt.viz.pose_error
    R, t = T_w2c[:3, :3], T_w2c[:3, 3]; Rg, tg = T_gt_w2c[:3, :3], T_gt_w2c[:3, 3]
    return float(np.rad2deg(Rotation.from_matrix(R @ Rg.T).magnitude())), float(np.linalg.norm(-(R.T @ t) + Rg.T @ tg))

def perturb(idx):
    r = np.random.default_rng(idx); T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", r.uniform(-np.pi, np.pi)).as_matrix(); T[:2, 3] = r.uniform(-10, 10, 2)  # velodyne x fwd, y left, z up
    return T

def sweep(idx): return np.fromfile(drive / "velodyne_points/data" / f"{idx:010d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
ids = sorted(int(Path(f).stem) for f in glob.glob(str(drive / "velodyne_points/data/*.bin")))[::a.stride]
if a.limit: ids = ids[:a.limit]
model = load_model(device="cuda"); rows = []
for n, idx in enumerate(ids):
    img = read_image(drive / "image_02/data" / f"{idx:010d}.png"); pts = sweep(idx)
    for mode in ("calib", "paper"):
        Tp = np.eye(4) if mode == "calib" else perturb(idx)
        cloud = pts @ Tp[:3, :3].T + Tp[:3, 3]; cen = cloud.mean(0); cloud = cloud - cen  # model input: perturbed, centroid-subtracted
        T_shift = np.eye(4); T_shift[:3, 3] = -cen
        T_gt = T_c_v @ np.linalg.inv(T_shift @ Tp)  # world(=input cloud frame) -> cam2
        t0 = time.perf_counter(); enc = encode_map(model, cloud.astype(np.float32), 0.02); t1 = time.perf_counter()
        out = localize(model, img, enc, K); t2 = time.perf_counter()
        r, t = err(out["T_w2c"], T_gt); rc, tc = err(out["T_w2c_coarse"], T_gt)
        rows.append(dict(idx=idx, mode=mode, rre=r, rte=t, rre_coarse=rc, rte_coarse=tc, n_pts=len(pts), t_encode=t1 - t0, t_localize=t2 - t1))
    if n % 10 == 0: print(f"[{n + 1}/{len(ids)}] idx {idx} " + " | ".join(f"{m}: {x['rre']:.2f} deg {x['rte']:.3f} m" for m, x in zip(("calib", "paper"), rows[-2:])), flush=True)

def summ(rs):
    f = lambda k: np.array([r[k] for r in rs])
    ok = (f("rre") < 5) & (f("rte") < 2)
    return dict(n=len(rs), recall_pct=100 * float(ok.mean()), rre_mean=float(f("rre").mean()), rre_median=float(np.median(f("rre"))), rte_mean=float(f("rte").mean()), rte_median=float(np.median(f("rte"))),
                rte_p95=float(np.percentile(f("rte"), 95)), rte_max=float(f("rte").max()), rre_max=float(f("rre").max()),
                coarse_rre_median=float(np.median(f("rre_coarse"))), coarse_rte_median=float(np.median(f("rte_coarse"))), coarse_rte_mean=float(f("rte_coarse").mean()),
                ms_encode_map=1e3 * float(f("t_encode").mean()), ms_localize=1e3 * float(f("t_localize").mean()))
summary = {m: summ([r for r in rows if r["mode"] == m]) for m in ("calib", "paper")}

# joint calibration: 3 disjoint sets of 6 frames spread over the drive
joint = []
if len(ids) >= 18:
    for s in range(3):
        sel = ids[s::len(ids) // 6][:6]
        frames = [(read_image(drive / "image_02/data" / f"{i:010d}.png"), K, sweep(i)) for i in sel]
        o = calibrate(model, frames); T = np.asarray(o["T_cam_lidar"])
        r, t = err(T, T_c_v); joint.append(dict(frames=[int(i) for i in sel], rot_err_deg=r, trans_err_m=float(np.linalg.norm(T[:3, 3] - T_c_v[:3, 3]))))
json.dump(dict(drive=str(drive), summary=summary, joint_calibration=joint, rows=rows), open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1)); print("joint calibration:", json.dumps(joint))
