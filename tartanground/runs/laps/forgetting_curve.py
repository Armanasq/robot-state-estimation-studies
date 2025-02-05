"""Forgetting curve: for each snapshot mesh, quality in the EARLY region (reference points / mesh samples within 8 m (3D) of poses of frames 0..29) vs the official reference.
usage: python forgetting_curve.py RUN_DIR ...  -> RUN_DIR/forgetting.csv  (frame, early_recall_5/10cm, early_precision_5/10cm, early_acc_median_m, all-region recall/precision@10cm)"""
import sys, glob, re, csv, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
R = "/home/arman/project/slam_paper/tartanground"; sys.path.insert(0, f"{R}/common"); import tg_gt
ref = tg_gt.reference(12.0, "lidar0"); ref = ref[np.random.default_rng(0).choice(len(ref), 600_000, replace=False)];  # ponytail: 600k random subsample of the reference for speed (shared CPU)
path = np.loadtxt(f"{R}/runs/laps/input/poses.txt")[:, [3, 7, 11]]; tr = cKDTree(ref)
early = cKDTree(path[:30]).query(ref)[0] < 8.0; tp = cKDTree(path)
for run in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f"{run}/snapshots/mesh_*.ply"))[::2]:  # every 2nd snapshot (frames 14,44,74,...)
        i = int(re.findall(r"mesh_(\d+)", f)[0]); m = o3d.io.read_triangle_mesh(f)
        if len(m.triangles) == 0: continue
        S = np.asarray(m.sample_points_uniformly(min(500_000, max(100_000, int(m.get_surface_area() / 0.02**2)))).points); tS = cKDTree(S)
        dr = tS.query(ref, workers=4)[0]; ds = tr.query(S, workers=4)[0]; se = cKDTree(path[:30]).query(S)[0] < 8.0; sa = tp.query(S)[0] < 12.0
        rows.append(dict(frame=i, early_recall_5cm=(dr[early] < .05).mean(), early_recall_10cm=(dr[early] < .10).mean(), early_precision_5cm=(ds[se] < .05).mean() if se.any() else np.nan,
          early_precision_10cm=(ds[se] < .10).mean() if se.any() else np.nan, early_acc_median_m=np.median(ds[se]) if se.any() else np.nan,
          all_recall_10cm=(dr < .10).mean(), all_precision_10cm=(ds[sa] < .10).mean()))
    with open(f"{run}/forgetting.csv", "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(run, "done", len(rows))
