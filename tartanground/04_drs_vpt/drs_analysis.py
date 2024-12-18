"""DRS-VPT per-frame analysis on TartanGround P0000 (paper protocol). Builds deliverables/metrics.csv.
Ground truth used (provenance): T_cam_lidar = [R_CAM_LIDAR | 0], DERIVED from the dataset's pose/axis conventions and VALIDATED against the PROVIDED rendered depth (00_data_audit).
Independent image-space validation (does NOT use the GT extrinsic): LiDAR points projected with a pose are compared with the PROVIDED rendered depth at the same pixels.
Run with any venv that has numpy/scipy/pandas (no GPU needed): python3 drs_analysis.py"""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T
DEL = Path(__file__).resolve().parent / "deliverables"; DEL.mkdir(exist_ok=True)

def project_stats(P_in, Tw2c, depth, zmin=1.0, tol=0.10):
    Xc = P_in @ Tw2c[:3, :3].T + Tw2c[:3, 3]; z = Xc[:, 2]; m = z > zmin
    u = np.round(T.FX * Xc[m, 0] / z[m] + T.CX).astype(int); v = np.round(T.FY * Xc[m, 1] / z[m] + T.CY).astype(int); ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 640)
    if ok.sum() < 20: return dict(n=int(ok.sum()), inlier=np.nan, mae=np.nan)
    dz = np.abs(depth[v[ok], u[ok]] - z[m][ok]); return dict(n=int(ok.sum()), inlier=float((dz < tol).mean()), mae=float(np.median(dz)))

def build():
    I = pickle.load(open(ROOT / "runs/drs_vpt/internals.pkl", "rb")); met = json.load(open(ROOT / "runs/drs_vpt/metrics.json")); rows = [r for r in met["rows"] if r["mode"] == "paper"]
    seq = T.TartanGroundSeq(); out = []
    for it, r in zip(I, rows):
        k = it["idx"]; pts = seq.lidar(k).astype(np.float64); Tp, cen = it["Tp"], it["cen"]; P_in = (pts @ Tp[:3, :3].T + Tp[:3, 3]) - cen; z = seq.depth(k)
        gt = project_stats(P_in, it["Tg"], z); co = project_stats(P_in, it["stages"][0], z); fi = project_stats(P_in, it["stages"][3], z)
        Pg = (T.R_CAM_LIDAR @ pts.T).T; fov = (Pg[:, 2] > 1) & (np.abs(Pg[:, 0]) < Pg[:, 2]) & (np.abs(Pg[:, 1]) < Pg[:, 2])       # LiDAR points inside the camera FOV (scene property, GT-independent of the estimate)
        u = np.clip(np.round(T.FX * Pg[fov, 0] / Pg[fov, 2] + T.CX).astype(int), 0, 639); v = np.clip(np.round(T.FY * Pg[fov, 1] / Pg[fov, 2] + T.CY).astype(int), 0, 639)
        cover = len(np.unique((v // 40) * 16 + (u // 40))) / 256.0; seg = seq.seg(k); nonsky = z[z < 100]
        out.append(dict(frame=k, n_lidar=len(pts), n_fov=int(fov.sum()), fov_coverage=cover, median_scene_depth=float(np.median(Pg[fov, 2])) if fov.any() else np.nan, sky_frac=float((z > 100).mean()),
                        ground_frac=float((seg == 143).mean()), building_frac=float((seg == 59).mean()), mean_conf=float(it["conf"].mean()),
                        rte_final=r["rte"], rre_final=r["rre"], rte_transformer=r["rte_coarse"], rre_transformer=r["rre_coarse"],
                        rte_L0=it["err"][1][1], rre_L0=it["err"][1][0], rte_L1=it["err"][2][1], rre_L1=it["err"][2][0],
                        depth_inlier_gt=gt["inlier"], depth_inlier_final=fi["inlier"], depth_inlier_transformer=co["inlier"], depth_mae_gt=gt["mae"], depth_mae_final=fi["mae"], depth_mae_transformer=co["mae"],
                        ms_encode=1e3 * r["t_encode"], ms_localize=1e3 * r["t_localize"]))
    df = pd.DataFrame(out)
    df["success"] = (df.rre_final < 5) & (df.rte_final < 2.0); df["precise"] = (df.rre_final < 1) & (df.rte_final < 0.05)
    df["mode"] = np.select([df.rre_final >= 90, df.rre_final >= 5, df.rte_final >= 2.0, df.rte_final >= 0.5], ["rotation flip (>=90 deg)", "rotation failure (5-90 deg)", "translation failure (>=2 m)", "degraded (0.5-2 m)"], "success (<0.5 m, <5 deg)")
    df.to_csv(DEL / "metrics.csv", index=False); return df

if __name__ == "__main__":
    df = build(); print(len(df), "frames ->", DEL / "metrics.csv"); print(df["mode"].value_counts().to_string())
    print("depth-consistency inliers (<10 cm): GT %.2f | final %.2f | transformer-only %.2f (median over frames)" % (df.depth_inlier_gt.median(), df.depth_inlier_final.median(), df.depth_inlier_transformer.median()))
