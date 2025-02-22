"""ATE (SE(3)/Umeyama-aligned, no scale) and RPE (1 s, 5 s) of SG-ODOM trajectories against the TartanGround ground truth.
GT = metadata/pose_lcam_front.txt (10 Hz; NED world, camera at base origin), converted to the ANYmal z-up convention (y,z negated,
R_gt = Rx(pi) R_meta Rx(pi) (world and body flip); verified against the bag base pose, see NOTES.md). Stamp of GT row i = GT_T0 + 0.1 i.
usage: evaluate.py <metadata_dir> <run_dir>... ; each run_dir holds <variant>_trajectory.csv; writes <run_dir>/metrics.json"""
import sys, json, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
GT_T0 = 16.92
def load_gt(meta):
    m = np.loadtxt(Path(meta) / 'pose_lcam_front.txt'); t = GT_T0 + 0.1 * np.arange(len(m))
    F = R.from_euler('x', 180, degrees=True); rot = F * R.from_quat(m[:, 3:7]) * F; return t, m[:, :3] * [1, -1, -1], rot  # world AND body flip (NED/FRD -> z-up/FLU)
def load_est(csv, variant_kind=None):
    d = np.genfromtxt(csv, delimiter=',', names=True, dtype=None, encoding=None)
    keep = np.ones(len(d), bool) if variant_kind is None else np.isin(d['kind'], variant_kind)
    d = d[keep]; t = d['timestamp_s']; _, u = np.unique(t, return_index=True); d = d[u]   # last-row-per-stamp not needed; drop duplicate stamps
    return d['timestamp_s'], np.stack([d['x'], d['y'], d['z']], 1), R.from_quat(np.stack([d['qx'], d['qy'], d['qz'], d['qw']], 1))
def interp_pose(t, p, r, tq):
    from scipy.spatial.transform import Slerp
    pq = np.stack([np.interp(tq, t, p[:, k]) for k in range(3)], 1); return pq, Slerp(t, r)(tq)
def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); H = (src - ms).T @ (dst - md) / len(src); U, _, Vt = np.linalg.svd(H)
    S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = (U @ S @ Vt).T; return Rm, md - Rm @ ms
def rpe(tq, p, r, g, gr, dt):
    n = int(round(dt / (tq[1] - tq[0]))); te, re = [], []
    for i in range(len(tq) - n):
        de = r[i].inv().apply(p[i + n] - p[i]); dg = gr[i].inv().apply(g[i + n] - g[i])
        te.append(np.linalg.norm(de - dg)); re.append(np.degrees((r[i].inv() * r[i + n] * (gr[i].inv() * gr[i + n]).inv()).magnitude()))
    return np.array(te), np.array(re)
def stats(x): return dict(rmse=float(np.sqrt((x ** 2).mean())), mean=float(x.mean()), median=float(np.median(x)), max=float(x.max()))
def evaluate(meta, run):
    tg, pg, rg = load_gt(meta); csv = next(Path(run).glob('*_trajectory.csv'))
    t, p, r = load_est(csv)
    t0, t1 = max(t[0], tg[0]), min(t[-1], tg[-1]); sel = (tg >= t0) & (tg <= t1); tq = tg[sel]
    pq, rq = interp_pose(t, p, r, tq); g, gr = pg[sel], rg[sel]
    Rm, tr = umeyama(pq, g); pa = pq @ Rm.T + tr; e = np.linalg.norm(pa - g, axis=1)
    # yaw+translation alignment (4-DoF; gravity observable) as a second view
    Rz, tz = umeyama_yaw(pq, g); pz = pq @ Rz.T + tz; ez = np.linalg.norm(pz - g, axis=1)
    out = dict(run=str(run), n_pose=int(sel.sum()), duration_s=float(tq[-1] - tq[0]), gt_path_m=float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum()),
               est_path_m=float(np.linalg.norm(np.diff(pq, axis=0), axis=1).sum()), ate_se3=stats(e), ate_yaw4dof=stats(ez),
               final_drift_se3_m=float(e[-1]), start_in_gt=float(t[0] - tg[0]))
    for dt in (1.0, 5.0):
        te, re = rpe(tq, pq, rq, g, gr, dt); out[f'rpe_{int(dt)}s_trans_m'] = stats(te); out[f'rpe_{int(dt)}s_rot_deg'] = stats(re)
    # update statistics (from the trajectory csv kinds)
    d = np.genfromtxt(csv, delimiter=',', names=True, dtype=None, encoding=None); kinds, c = np.unique(d['kind'], return_counts=True); out['rows_by_kind'] = dict(zip(kinds.tolist(), c.tolist()))
    for k in ('touchdown_contact', 'periodic_contact'):
        out['n_' + k] = int((d['kind'] == k).sum())
    nu = out.get('n_touchdown_contact', 0) + out.get('n_periodic_contact', 0); span = d['timestamp_s'][-1] - d['timestamp_s'][0]
    out['update_rate_hz'] = float(nu / span); out['logged_span_s'] = float(span)
    mt = next(Path(run).glob('*_metrics.csv'), None)
    if mt: out['node_metrics'] = dict(zip(*[x.strip().split(',') for x in open(mt).read().strip().splitlines()[:2]]))
    json.dump(out, open(Path(run) / 'metrics.json', 'w'), indent=1); return out
def umeyama_yaw(src, dst):
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    s = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(); c = (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum(); th = np.arctan2(s, c)
    Rz = R.from_euler('z', th).as_matrix(); return Rz, md - Rz @ ms
if __name__ == '__main__':
    for run in sys.argv[2:]:
        o = evaluate(sys.argv[1], run); print(run); print(json.dumps({k: v for k, v in o.items() if k != 'node_metrics'}, indent=1))
