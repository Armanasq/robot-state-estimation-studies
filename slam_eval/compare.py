"""Score every method with the same metric code (run_slam.metrics) and plot a comparison.
usage: python3 compare.py <drive_dir> <calib_dir> <out_dir>   (needs run_slam.py, run_kiss.py and ORB-SLAM3 runs done)
"""
import json, re, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_slam import metrics, out, T_cam0_velo

Tvc = np.linalg.inv(T_cam0_velo)
gt_cam, gt_vel = np.load(out / "gt_cam.npy"), np.load(out / "gt_vel.npy")
ids = np.load(out / "lidar_ids.npy")  # frame index of each LiDAR scan (raw drives can miss scans)
all_ids = np.arange(len(gt_vel))

def load_orb(f):  # KITTI format: 12 numbers/row, row-major 3x4 T_w_cam0 (world = first camera frame)
    a = np.loadtxt(f).reshape(-1, 3, 4); P = np.tile(np.eye(4), (len(a), 1, 1)); P[:, :3] = a; return P

def orb_time(log):
    return float(re.search(r"mean tracking time: ([\d.e-]+)", open(log).read()).group(1))

rows, trajs = [], {}
old = {m["name"]: m for m in json.load(open(out / "results.json"))["results"]}
for k, m in old.items():
    rows.append({**m, "name": k});
trajs["Stereo VO (mine)"] = (np.array([Tvc @ p @ np.linalg.inv(Tvc) for p in np.load(out / "stereo_vo.npy")]), all_ids); trajs["LiDAR ICP s2submap (mine)"] = (np.load(out / "lidar_scan2submap.npy"), ids)

orb_runs = [load_orb(f) for f in sorted(glob.glob(str(out / "orb_run/r*/CameraTrajectory.txt")))]
orb_t = [orb_time(f) for f in sorted(glob.glob(str(out / "orb_run/r*/orb.log")))]
ates = []
for i, P in enumerate(orb_runs):
    m = metrics(P, gt_cam, "ORB-SLAM3 stereo"); ates.append(m)
spread = {k: (float(np.mean([a[k] for a in ates])), float(np.std([a[k] for a in ates])), float(np.ptp([a[k] for a in ates]))) for k in ("ATE_rmse_SE3aligned_m", "ATE_rmse_anchored_m", "final_drift_m", "RPE10_trans_pct")}
m = dict(ates[0]); m.update(name="ORB-SLAM3 stereo (no GUI, no loop closure fired)", ms_per_frame=1e3 * float(np.mean(orb_t)), fps=1 / float(np.mean(orb_t)), n_runs=len(orb_runs), run_to_run=spread)
rows.append(m); trajs["ORB-SLAM3 stereo"] = (np.array([Tvc @ p @ np.linalg.inv(Tvc) for p in orb_runs[0]]), all_ids)

for v in ("plain", "kitti"):
    P = np.load(out / f"kiss_{v}.npy"); t = np.load(out / f"kiss_{v}_times.npy")
    m = metrics(P, gt_vel[ids], f"KISS-ICP ({v})"); m.update(ms_per_frame=1e3 * float(t[1:].mean()), fps=1 / float(t[1:].mean())); rows.append(m); trajs[f"KISS-ICP ({v})"] = (P, ids)

json.dump(rows, open(out / "comparison.json", "w"), indent=1)
print(f"{'method':52s} {'ATEal':>6s} {'ATEanc':>6s} {'drift':>6s} {'d%':>5s} {'RPE10%':>6s} {'rot°/m':>6s} {'ms/f':>6s}")
for r in rows:
    print(f"{r['name'][:52]:52s} {r['ATE_rmse_SE3aligned_m']:6.2f} {r['ATE_rmse_anchored_m']:6.2f} {r['final_drift_m']:6.2f} {r['final_drift_pct']:5.1f} {r['RPE10_trans_pct']:6.1f} {r['RPE10_rot_deg_per_m']:6.2f} {r['ms_per_frame']:6.1f}")
print("ORB-SLAM3 run-to-run over", len(orb_runs), "runs (mean, std, range):", {k: tuple(round(x, 4) for x in v) for k, v in spread.items()})

# plot: top-down trajectories + anchored error
cols = plt.cm.tab10.colors; fig, ax = plt.subplots(1, 2, figsize=(14, 5))
g = gt_vel[:, :3, 3]; ax[0].plot(g[:, 0], g[:, 1], "k", lw=3, label="OXTS GT")
for (k, (P, ix)), c in zip(trajs.items(), cols):
    # all trajectories are in the frame-0 velodyne frame; compare against GT at the same frame indices
    p = P[:, :3, 3]; ax[0].plot(p[:, 0], p[:, 1], color=c, label=k); ax[1].plot(ix[:len(p)] / 10, np.linalg.norm(p - g[ix[:len(p)]], axis=1), color=c, label=k)
ax[0].set_xlabel("x forward (m)"); ax[0].set_ylabel("y left (m)"); ax[0].set_title("top-down, velodyne frame 0"); ax[0].axis("equal"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("position error (m)"); ax[1].set_title("error vs OXTS (anchored at frame 0)"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(out / "comparison.png", dpi=110); print("wrote comparison.png")
