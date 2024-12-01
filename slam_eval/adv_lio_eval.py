"""Evaluate GenZ-ICP / GenZ-LIO / RKO-LIO (out_adv*/lio/*.npy from adv_lio_run.py) next to the five existing methods.
ADV_DRIVE=0052|0009 python3 adv_lio_eval.py
Fair comparison with delayed/dropped scans: each method is evaluated on ITS OWN valid frame ids, and for each row every trajectory (incl. the
existing five) is re-anchored at that row's first frame (est and GT both start at identity) and restricted to the same ids.
"""
import json
import numpy as np
import adv_data as A

LIO = A.ADV / "lio"; d = A.load(); gt = d["gt_vel"]
NEW = {"genz_icp": "GenZ-ICP 0.3.2", "genz_lio": "GenZ-LIO 0.1.1", "rko_lio": "RKO-LIO 0.4.3"}
est = {k: np.load(LIO / f"{k}.npy") for k in NEW}; ids = {k: np.load(LIO / f"{k}_ids.npy") for k in NEW}; ms = {k: float(np.mean(np.load(LIO / f"{k}_ms.npy"))) for k in NEW}
rows = []

def evaluate(name, P, ids_, ms_=np.nan):
    """P: (len(ids_),4,4) poses in any common frame, aligned with frame ids ids_"""
    g = gt[ids_]; e = np.einsum("ij,njk->nik", np.linalg.inv(P[0]), P); g = np.einsum("ij,njk->nik", np.linalg.inv(g[0]), g)
    m = A.metrics(e, g, name); m["path_ratio"] = float(np.linalg.norm(np.diff(e[:, :3, 3], axis=0), axis=1).sum() / m["gt_path_m"]); m["ms"] = ms_; m["first_id"] = int(ids_[0]); m["n"] = len(ids_)
    return m

for k, nm in NEW.items():
    ii = ids[k]; own = evaluate(nm, est[k], ii, ms[k]); rows.append(own)
    for b in ("ORB-SLAM3 stereo", "KISS-ICP"):   # same frames, same anchoring, for reference
        r = evaluate(f"  {b} [same frames]", d["traj"][b][ii], ii); rows.append(r)
print(f"{A.TITLE}: GT path {d['path']:.1f} m, OXTS pos. accuracy ~{d['oxts_acc']:.2f} m")
print(f"{'method':34s} {'first':>5s} {'n':>4s} {'ATE_al':>7s} {'ATE_anch':>8s} {'final':>7s} {'RPE10%':>7s} {'path%':>6s} {'ms':>6s}")
for r in rows:
    print(f"{r['name']:34s} {r['first_id']:5d} {r['n']:4d} {r['ATE_rmse_SE3aligned_m']:7.3f} {r['ATE_rmse_anchored_m']:8.3f} {r['final_drift_m']:7.2f} {r['RPE10_trans_pct']:7.2f} {100*r['path_ratio']:6.1f} {r['ms']:6.1f}")
json.dump(rows, open(LIO / "lio_metrics.json", "w"), indent=1)
